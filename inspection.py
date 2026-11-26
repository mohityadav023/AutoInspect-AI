import cv2
import json
import os
from datetime import datetime
from collections import Counter
from ultralytics import YOLO
from image_processing import process_image

# -------------------- CONFIGURATION --------------------
IMAGE_PATH = "sample_images/test_car.jpg"
MODEL_PATH = "models/best.pt"
OUTPUT_DIR = "outputs"
CONFIDENCE = 0.40
DISCLAIMER = "AI-assisted preliminary inspection. Manual verification is required."

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------- LOAD MODEL --------------------
print("Loading damage detection model...")
model = YOLO(MODEL_PATH)
print("Model loaded successfully.")

# -------------------- OPENCV PROCESSING --------------------
print("\nStarting OpenCV processing...")
process_image(IMAGE_PATH)

# -------------------- YOLO INFERENCE --------------------
print("\nStarting YOLO damage detection...")
result = model.predict(
    source=IMAGE_PATH,
    imgsz=640,
    conf=CONFIDENCE,
    iou=0.45,
    max_det=30,
    device="cpu",
    verbose=False,
)[0]

# -------------------- EXTRACT DETECTIONS --------------------
detections = []
for box in result.boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

    detections.append({
        "damage": model.names[class_id],
        "class_id": class_id,
        "confidence": round(confidence, 4),
        "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    })

counts = dict(Counter(item["damage"] for item in detections))
average_confidence = (
    sum(item["confidence"] for item in detections) / len(detections)
    if detections else 0
)

report = {
    "project": "AutoInspect AI",
    "image": IMAGE_PATH,
    "inspection_time": datetime.now().astimezone().isoformat(timespec="seconds"),
    "inspection_status": "Needs Inspection" if detections else "No Damage Detected by AI",
    "total_detections": len(detections),
    "damage_categories": counts,
    "average_confidence": round(average_confidence, 4),
    "detections": detections,
    "disclaimer": DISCLAIMER,
}

# -------------------- SAVE REPORT --------------------
report_path = os.path.join(OUTPUT_DIR, "inspection_report.json")
with open(report_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# -------------------- SAVE ANNOTATED IMAGE --------------------
annotated_path = os.path.join(OUTPUT_DIR, "final_inspection.jpg")
cv2.imwrite(annotated_path, result.plot())

# -------------------- CONSOLE SUMMARY --------------------
print("\n========== AUTOINSPECT AI REPORT ==========")
print("Image:", IMAGE_PATH)
print("Status:", report["inspection_status"])
print("Total detections:", len(detections))
print("Average confidence:", f"{average_confidence:.2%}")

for item in detections:
    print(
        f'- {item["damage"]}: {item["confidence"]:.2%} '
        f'box={item["bounding_box"]}'
    )

print("\nDisclaimer:", DISCLAIMER)
print("\nGenerated files:")
print(f"- {report_path}")
print(f"- {annotated_path}")
print("\nInspection completed.")
