import streamlit as st
import cv2
import json
import numpy as np
from datetime import datetime
from collections import Counter
from ultralytics import YOLO

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="AutoInspect AI", page_icon="🚗", layout="wide")

# -------------------- STYLING --------------------
st.markdown("""
<style>
.stApp { background: #f5f7fb; }
.block-container { padding-top: 1.5rem; }
[data-testid="stMetric"] {
    background: white; padding: 14px; border: 1px solid #e5e7eb;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "models/best.pt"
DISCLAIMER = "AI-assisted preliminary inspection. Manual verification is required."

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

def resize_image(image, max_dimension=1280):
    h, w = image.shape[:2]
    if max(h, w) > max_dimension:
        scale = max_dimension / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)))
    return image

def process_image(image):
    image = resize_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(
        edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contour_image = image.copy()
    cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
    return {
        "original": image,
        "grayscale": gray,
        "blurred": blurred,
        "edges": edges,
        "contours": contour_image,
        "contour_count": len(contours),
    }

def detect_damage(model, image, confidence):
    results = model.predict(
        source=image,
        imgsz=640,
        conf=confidence,
        iou=0.45,
        device="cpu",
        max_det=30,
        verbose=False,
    )
    result = results[0]
    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        score = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        detections.append({
            "damage": model.names[class_id],
            "class_id": class_id,
            "confidence": round(score, 4),
            "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        })

    return detections, result.plot()

def build_report(image_name, detections):
    counts = dict(Counter(d["damage"] for d in detections))
    avg_conf = (
        sum(d["confidence"] for d in detections) / len(detections)
        if detections else 0
    )
    return {
        "project": "AutoInspect AI",
        "image": image_name,
        "inspection_time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "inspection_status": "Needs Inspection" if detections else "No Damage Detected by AI",
        "total_detections": len(detections),
        "damage_categories": counts,
        "average_confidence": round(avg_conf, 4),
        "detections": detections,
        "disclaimer": DISCLAIMER,
    }

# -------------------- SIDEBAR --------------------
st.sidebar.title("🚗 AutoInspect AI")
st.sidebar.caption("Automotive Visual Inspection System")
st.sidebar.divider()
confidence = st.sidebar.slider(
    "Detection confidence", 0.10, 0.90, 0.40, 0.05,
    help="Higher values reduce low-confidence detections but may miss subtle damage."
)
st.sidebar.info("AI Engine: YOLOv8\n\nImage Processing: OpenCV\n\nInference: CPU")

# -------------------- MAIN UI --------------------
st.title("🚗 Automotive Damage Inspection")
st.write("Upload a vehicle image to run an AI-assisted preliminary damage inspection.")
st.caption("Prototype system — results must be verified by a human inspector.")
st.divider()

uploaded_file = st.file_uploader(
    "Upload vehicle image", type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded_file:
    raw = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Unable to read this image. Please upload a valid image.")
        st.stop()

    st.success(f"Image ready: {uploaded_file.name}")

    try:
        model = load_model()
    except Exception as exc:
        st.error(f"Could not load model at {MODEL_PATH}: {exc}")
        st.stop()

    if st.button("🔍 Start Damage Inspection", type="primary", use_container_width=True):
        with st.spinner("Analyzing image on CPU..."):
            processed = process_image(image)
            detections, annotated = detect_damage(
                model, processed["original"], confidence
            )
            report = build_report(uploaded_file.name, detections)
            st.session_state["inspection_result"] = {
                "image_name": uploaded_file.name,
                "processed": processed,
                "detections": detections,
                "annotated": annotated,
                "report": report,
            }

    result_data = st.session_state.get("inspection_result")
    if result_data and result_data["image_name"] == uploaded_file.name:
        detections = result_data["detections"]
        processed = result_data["processed"]
        annotated = result_data["annotated"]
        report = result_data["report"]

        st.divider()
        st.subheader("Inspection Summary")
        status = report["inspection_status"]
        if detections:
            st.warning(f"**{status}** — AI flagged {len(detections)} possible damage area(s).")
        else:
            st.success(f"**{status}** — no detections were found above the selected threshold.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total detections", len(detections))
        c2.metric("Damage categories", len(report["damage_categories"]))
        c3.metric("Average confidence", f'{report["average_confidence"]:.1%}')

        left, right = st.columns(2)
        with left:
            st.markdown("**Original image**")
            st.image(cv2.cvtColor(processed["original"], cv2.COLOR_BGR2RGB), use_container_width=True)
        with right:
            st.markdown("**AI detection overlay**")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        st.subheader("Detected Damage Details")
        if detections:
            st.dataframe(
                [{
                    "Damage type": d["damage"],
                    "Confidence": f'{d["confidence"]:.1%}',
                    "Bounding box (x1, y1, x2, y2)": (
                        f'{d["bounding_box"]["x1"]}, {d["bounding_box"]["y1"]}, '
                        f'{d["bounding_box"]["x2"]}, {d["bounding_box"]["y2"]}'
                    ),
                } for d in detections],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No damage detected above the selected confidence threshold. This does not guarantee that the vehicle is damage-free.")

        with st.expander("OpenCV image processing"):
            tabs = st.tabs(["Grayscale", "Gaussian blur", "Canny edges", "Contours"])
            tabs[0].image(processed["grayscale"], use_container_width=True)
            tabs[1].image(processed["blurred"], use_container_width=True)
            tabs[2].image(processed["edges"], use_container_width=True)
            tabs[3].image(
                cv2.cvtColor(processed["contours"], cv2.COLOR_BGR2RGB),
                caption=f'Contours found: {processed["contour_count"]}',
                use_container_width=True,
            )

        st.subheader("Inspection Report")
        st.json(report)
        st.download_button(
            "⬇ Download JSON inspection report",
            data=json.dumps(report, indent=2),
            file_name="autoinspect_report.json",
            mime="application/json",
            use_container_width=True,
        )
        ok, encoded = cv2.imencode(".jpg", annotated)
        if ok:
            st.download_button(
                "⬇ Download annotated inspection image",
                data=encoded.tobytes(),
                file_name="autoinspect_annotated.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )
        st.caption(DISCLAIMER)
else:
    st.info("Upload a vehicle image to begin.")
