"""Evaluate an AutoInspect YOLO model against CVAT-exported ground-truth boxes.

Expected project structure:
    models/best.pt
    evaluation_dataset/cvat_export/images/
    evaluation_dataset/cvat_export/labels/train/
    evaluation_dataset/cvat_export/data.yaml

Run from the project root:
    python evaluate_model.py

Class IDs are mapped by comparing CVAT data.yaml class names with model.names.
This avoids relying on a hard-coded swap of class IDs 8 and 9.
"""

from pathlib import Path
from collections import defaultdict
import json
import math
import re
import sys

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"
DATASET_DIR = ROOT / "evaluation_dataset" / "cvat_export"
IMAGE_DIR = DATASET_DIR / "images"
LABEL_DIR = DATASET_DIR / "labels" / "train"
DATA_YAML = DATASET_DIR / "data.yaml"
REPORT_DIR = ROOT / "evaluation_dataset" / "reports"

# Operating point used for the displayed precision / recall / F1.
CONF_THRESHOLD = 0.25

# Lower confidence threshold is used to build the confidence-ranked AP curve.
AP_CONF_THRESHOLD = 0.001

IOU_THRESHOLD = 0.50
IMAGE_SIZE = 640
NMS_IOU_THRESHOLD = 0.70
MAX_DETECTIONS = 300

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}


def as_name_dict(names):
    """Convert Ultralytics or YAML class names into {integer_id: name}."""
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, (list, tuple)):
        return {index: str(value) for index, value in enumerate(names)}
    return {}


def normalize_class_name(value):
    """Normalize names such as '8 scratch' or '8: scratch' to 'scratch'."""
    name = str(value).strip().lower()
    name = re.sub(r"^\s*\d+\s*[:.)-]?\s*", "", name)
    return re.sub(r"\s+", " ", name).strip()


def build_class_mapping(model_names):
    """Build CVAT class ID -> model class ID mapping using class names."""
    model_by_name = {
        normalize_class_name(name): class_id
        for class_id, name in model_names.items()
    }

    if not DATA_YAML.is_file():
        print(
            f"Warning: {DATA_YAML} not found. "
            "Using identity class-ID mapping."
        )
        return {}, "identity_fallback_no_data_yaml"

    try:
        with DATA_YAML.open("r", encoding="utf-8") as file:
            dataset_config = yaml.safe_load(file) or {}
        cvat_names = as_name_dict(dataset_config.get("names"))
    except Exception as exc:
        print(f"Warning: could not read data.yaml ({exc}). Using identity mapping.")
        return {}, "identity_fallback_yaml_error"

    if not cvat_names:
        print("Warning: data.yaml has no readable 'names' field. Using identity mapping.")
        return {}, "identity_fallback_no_names"

    mapping = {}
    for cvat_id, cvat_name in cvat_names.items():
        normalized = normalize_class_name(cvat_name)
        if normalized in model_by_name:
            mapping[cvat_id] = model_by_name[normalized]
        else:
            print(
                f"Warning: CVAT class {cvat_id} ({cvat_name!r}) "
                "does not match a model class name. Keeping its numeric ID."
            )
            mapping[cvat_id] = cvat_id

    print("\nClass ID mapping (CVAT -> model):")
    for cvat_id, model_id in sorted(mapping.items()):
        cvat_name = cvat_names.get(cvat_id, str(cvat_id))
        model_name = model_names.get(model_id, str(model_id))
        print(f"  {cvat_id}: {cvat_name} -> {model_id}: {model_name}")

    return mapping, "matched_by_class_name_from_data_yaml"


def read_labels(label_path, width, height, class_id_map):
    """Read normalized YOLO labels and convert them to pixel xyxy boxes."""
    items = []
    if not label_path.exists():
        return items

    for line_no, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            print(
                f"Warning: malformed label {label_path.name}, "
                f"line {line_no}; skipped"
            )
            continue

        try:
            cvat_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:])
        except ValueError:
            print(
                f"Warning: invalid label {label_path.name}, "
                f"line {line_no}; skipped"
            )
            continue

        values = (xc, yc, bw, bh)
        if not all(math.isfinite(value) for value in values):
            print(
                f"Warning: non-finite coordinates in {label_path.name}, "
                f"line {line_no}; skipped"
            )
            continue
        if bw <= 0 or bh <= 0:
            print(
                f"Warning: non-positive box size in {label_path.name}, "
                f"line {line_no}; skipped"
            )
            continue

        # YOLO format: class_id x_center y_center width height,
        # all coordinates normalized to the original image dimensions.
        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        # Keep coordinates within the image, protecting evaluation from
        # small rounding excursions outside the image boundary.
        x1 = min(max(x1, 0.0), float(width))
        y1 = min(max(y1, 0.0), float(height))
        x2 = min(max(x2, 0.0), float(width))
        y2 = min(max(y2, 0.0), float(height))

        if x2 <= x1 or y2 <= y1:
            print(
                f"Warning: empty/out-of-image box in {label_path.name}, "
                f"line {line_no}; skipped"
            )
            continue

        items.append({
            "class_id": class_id_map.get(cvat_id, cvat_id),
            "cvat_class_id": cvat_id,
            "box": [x1, y1, x2, y2],
        })

    return items


def iou(box_a, box_b):
    """Calculate intersection over union for two xyxy boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_predictions(predictions, ground_truth, class_aware=True):
    """Greedy confidence-ordered one-to-one matching."""
    used_gt = set()
    tp_flags = []
    fp_flags = []
    best_ious = []

    ordered = sorted(
        predictions,
        key=lambda item: item["confidence"],
        reverse=True,
    )

    for pred in ordered:
        best_overlap = 0.0
        best_index = None

        for index, gt in enumerate(ground_truth):
            if index in used_gt:
                continue
            if class_aware and gt["class_id"] != pred["class_id"]:
                continue

            overlap = iou(pred["box"], gt["box"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_index = index

        best_ious.append(best_overlap)
        if best_index is not None and best_overlap >= IOU_THRESHOLD:
            used_gt.add(best_index)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    missed = len(ground_truth) - len(used_gt)
    return ordered, tp_flags, fp_flags, missed, best_ious


def calculate_ap(tp_flags, fp_flags, ground_truth_count):
    """Calculate interpolated AP using the precision envelope."""
    if ground_truth_count == 0:
        return None
    if not tp_flags:
        return 0.0

    true_positives = np.cumsum(tp_flags)
    false_positives = np.cumsum(fp_flags)
    recall = true_positives / ground_truth_count
    precision = true_positives / np.maximum(
        true_positives + false_positives, 1
    )

    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([1.0], precision, [0.0]))

    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])

    changes = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum(
        (recall[changes + 1] - recall[changes]) * precision[changes + 1]
    ))


def class_name_for(class_id, model_names):
    return model_names.get(class_id, str(class_id))


def main():
    if not MODEL_PATH.is_file():
        sys.exit(f"Model file not found: {MODEL_PATH}")
    if not IMAGE_DIR.is_dir() or not LABEL_DIR.is_dir():
        sys.exit(
            "Dataset folders missing. Expected:\n"
            f"  {IMAGE_DIR}\n"
            f"  {LABEL_DIR}"
        )

    image_paths = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        sys.exit(f"No supported images found in {IMAGE_DIR}")

    print("Loading model...")
    model = YOLO(str(MODEL_PATH))
    model_names = as_name_dict(model.names)
    class_id_map, mapping_source = build_class_mapping(model_names)

    report_images = []
    all_predictions = []
    gt_by_image = {}
    gt_counts = defaultdict(int)
    practical_counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    no_label_image_fp = 0
    no_label_count = 0
    total_class_agnostic_matches = 0
    total_best_iou_for_gt = []

    print(f"\nEvaluating {len(image_paths)} images...\n")

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable image: {image_path.name}")
            continue

        height, width = image.shape[:2]
        label_path = LABEL_DIR / f"{image_path.stem}.txt"
        ground_truth = read_labels(
            label_path, width, height, class_id_map
        )
        gt_by_image[image_path.name] = ground_truth

        if not label_path.exists():
            no_label_count += 1

        for gt in ground_truth:
            gt_counts[gt["class_id"]] += 1

        result = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=AP_CONF_THRESHOLD,
            iou=NMS_IOU_THRESHOLD,
            max_det=MAX_DETECTIONS,
            verbose=False,
            save=False,
        )[0]

        predictions = []
        if result.boxes is not None:
            for box in result.boxes:
                predictions.append({
                    "class_id": int(box.cls.item()),
                    "confidence": float(box.conf.item()),
                    "box": [float(value) for value in box.xyxy[0].tolist()],
                    "image": image_path.name,
                })

        all_predictions.extend(predictions)

        operating_predictions = [
            pred for pred in predictions
            if pred["confidence"] >= CONF_THRESHOLD
        ]

        ordered, tp_flags, fp_flags, missed, best_ious = match_predictions(
            operating_predictions, ground_truth, class_aware=True
        )

        for pred, tp, fp in zip(ordered, tp_flags, fp_flags):
            counts = practical_counts[pred["class_id"]]
            counts["tp"] += tp
            counts["fp"] += fp
            if fp and not ground_truth:
                no_label_image_fp += 1

        matched_per_class = defaultdict(int)
        for pred, tp in zip(ordered, tp_flags):
            if tp:
                matched_per_class[pred["class_id"]] += 1

        for class_id in {gt["class_id"] for gt in ground_truth}:
            class_gt_count = sum(
                gt["class_id"] == class_id for gt in ground_truth
            )
            practical_counts[class_id]["fn"] += (
                class_gt_count - matched_per_class[class_id]
            )

        # Diagnostic only: if class-agnostic matching succeeds but
        # class-aware matching fails, the class IDs may be inconsistent.
        _, agnostic_tp, _, _, _ = match_predictions(
            operating_predictions, ground_truth, class_aware=False
        )
        class_agnostic_matches = sum(agnostic_tp)
        total_class_agnostic_matches += class_agnostic_matches

        report_images.append({
            "image": image_path.name,
            "image_dimensions": {"width": width, "height": height},
            "ground_truth": len(ground_truth),
            "predictions_at_conf_threshold": len(ordered),
            "matched_class_aware": sum(tp_flags),
            "matched_class_agnostic_diagnostic": class_agnostic_matches,
            "missed": missed,
            "false_positives": sum(fp_flags),
            "label_file_exists": label_path.exists(),
            "best_iou_per_prediction": [
                round(value, 4) for value in best_ious
            ],
        })

        print(
            f"{image_path.name}: GT={len(ground_truth)}, "
            f"pred={len(ordered)}, TP={sum(tp_flags)}, "
            f"FP={sum(fp_flags)}, FN={missed}, "
            f"class-agnostic matches={class_agnostic_matches}"
        )

    # AP is calculated from all predictions at the low AP confidence threshold.
    class_ids = sorted(set(gt_counts) | {p["class_id"] for p in all_predictions})
    per_class = {}
    ap_values = []

    for class_id in class_ids:
        class_predictions = sorted(
            (pred for pred in all_predictions if pred["class_id"] == class_id),
            key=lambda pred: pred["confidence"],
            reverse=True,
        )

        matched_gt = set()
        ap_tp = []
        ap_fp = []

        for pred in class_predictions:
            best_overlap = 0.0
            best_key = None

            for index, gt in enumerate(gt_by_image.get(pred["image"], [])):
                key = (pred["image"], index)
                if key in matched_gt or gt["class_id"] != class_id:
                    continue

                overlap = iou(pred["box"], gt["box"])
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_key = key

            if best_key is not None and best_overlap >= IOU_THRESHOLD:
                matched_gt.add(best_key)
                ap_tp.append(1)
                ap_fp.append(0)
            else:
                ap_tp.append(0)
                ap_fp.append(1)

        ap = calculate_ap(ap_tp, ap_fp, gt_counts[class_id])
        if ap is not None:
            ap_values.append(ap)

        counts = practical_counts[class_id]
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class[str(class_id)] = {
            "name": class_name_for(class_id, model_names),
            "ground_truth_objects": gt_counts[class_id],
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "F1": round(f1, 4),
            "AP50": round(ap, 4) if ap is not None else None,
        }

    total_tp = sum(value["tp"] for value in practical_counts.values())
    total_fp = sum(value["fp"] for value in practical_counts.values())
    total_fn = sum(value["fn"] for value in practical_counts.values())

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    map50 = float(np.mean(ap_values)) if ap_values else 0.0

    report = {
        "images_evaluated": len(report_images),
        "images_without_label_txt_treated_as_negative": no_label_count,
        "confidence_threshold": CONF_THRESHOLD,
        "AP_confidence_threshold": AP_CONF_THRESHOLD,
        "IoU_threshold": IOU_THRESHOLD,
        "NMS_IoU_threshold": NMS_IOU_THRESHOLD,
        "class_mapping_source": mapping_source,
        "CVAT_to_model_class_id_mapping": {
            str(key): value for key, value in sorted(class_id_map.items())
        },
        "overall": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "F1": round(f1, 4),
            "mAP50": round(map50, 4),
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "false_positives_on_images_without_label_txt": no_label_image_fp,
            "class_agnostic_matches_diagnostic": total_class_agnostic_matches,
        },
        "per_class": per_class,
        "per_image": report_images,
        "evaluation_notes": [
            "CVAT class IDs are mapped to model class IDs by matching class names in data.yaml to model.names.",
            "Class-agnostic matches are diagnostic only; official TP/FP/FN still require the predicted class to match the ground-truth class.",
            "Images without a matching labels/train/<image-name>.txt file are treated as negative images. Confirm these images are genuinely undamaged.",
            "A low class-aware match count with higher class-agnostic matches suggests a class-ID or class-prediction issue.",
            "If both class-aware and class-agnostic matches are low, inspect annotation boxes, image dimensions, and prediction localization.",
        ],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORT_DIR / "evaluation_metrics.json"
    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Images evaluated: {len(report_images)}")
    print(f"Precision:        {precision:.2%}")
    print(f"Recall:           {recall:.2%}")
    print(f"F1 score:         {f1:.2%}")
    print(f"mAP@50:           {map50:.2%}")
    print(f"TP / FP / FN:     {total_tp} / {total_fp} / {total_fn}")
    print(f"FP on no-label images: {no_label_image_fp}")
    print(f"Class-agnostic diagnostic matches: {total_class_agnostic_matches}")
    print(f"\nDetailed report: {output_path}")


if __name__ == "__main__":
    main()
