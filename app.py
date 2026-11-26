import streamlit as st
import cv2
import json
import numpy as np
from datetime import datetime
from collections import Counter
from ultralytics import YOLO

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="AutoInspect AI | Vehicle Inspection",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "models/best.pt"
DISCLAIMER = "AI-assisted preliminary inspection. Manual verification is required."

# --------------------------------------------------
# PROFESSIONAL UI THEME
# --------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --page: #f4f5f7;
    --surface: #ffffff;
    --surface-soft: #f8f9fb;
    --ink: #171a21;
    --muted: #727987;
    --line: #e6e8ed;
    --accent: #3157c8;
    --accent-soft: #edf1ff;
}
.stApp {
    background: var(--page);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] { background: rgba(244,245,247,.96); }
.block-container {
    max-width: 1440px;
    padding: 1.4rem 2.1rem 3rem;
}
h1, h2, h3 {
    color: var(--ink) !important;
    font-family: 'Manrope', sans-serif !important;
    letter-spacing: -.45px;
}
h1 { font-size: 2rem !important; font-weight: 800 !important; }
h2 { font-size: 1.2rem !important; font-weight: 700 !important; }
h3 { font-size: 1rem !important; font-weight: 700 !important; }
p, label, .stMarkdown { color: var(--ink); }
small, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }
[data-testid="stSidebar"] {
    background: #fff;
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] * { color: var(--ink); }
[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 15px 17px;
    box-shadow: 0 2px 8px rgba(20,28,45,.025);
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; }
[data-testid="stMetricValue"] {
    color: var(--ink) !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
}
[data-testid="stFileUploader"] {
    background: var(--surface-soft);
    border: 1px dashed #c9ced8;
    border-radius: 12px;
    padding: 12px;
}
[data-testid="stFileUploader"] section { background: transparent; }
.stButton > button, .stDownloadButton > button {
    min-height: 43px;
    border-radius: 8px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: #fff;
    font-weight: 600;
    transition: background .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #2447ad;
    border-color: #2447ad;
    color: #fff;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 13px;
}
hr { border-color: var(--line) !important; }
[data-testid="stAlert"] { border-radius: 10px; }
div[data-testid="stTabs"] button { font-weight: 600; }
.eyebrow {
    color: #818895;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.35px;
    text-transform: uppercase;
}
.muted-copy { color: #737b89; font-size: 13px; }
.panel-title { font-family: 'Manrope',sans-serif; font-size: 17px; font-weight: 700; color: #171a21; }
.topline {
    display:flex; justify-content:space-between; align-items:center;
    border-bottom:1px solid #e6e8ed; padding-bottom:14px; margin-bottom:22px;
}
.brand {
    font-family:'Manrope',sans-serif; font-size:14px; font-weight:800;
    letter-spacing:1.4px; color:#1b2230;
}
.brand-mark {
    display:inline-block; width:8px; height:8px; border-radius:2px;
    background:#3157c8; margin-right:9px;
}
.status-neutral {
    display:inline-block; padding:6px 10px; border-radius:6px;
    background:#edf1ff; color:#3157c8; font-size:11px; font-weight:700;
    letter-spacing:.5px;
}
.status-warning {
    display:inline-block; padding:6px 10px; border-radius:6px;
    background:#fff4df; color:#95620c; font-size:11px; font-weight:700;
}
.status-ok {
    display:inline-block; padding:6px 10px; border-radius:6px;
    background:#e9f6ee; color:#247343; font-size:11px; font-weight:700;
}
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; }
@media (max-width: 900px) {
    .block-container { padding: 1rem .8rem 2rem; }
    h1 { font-size: 1.6rem !important; }
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MODEL AND IMAGE PROCESSING
# --------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    return YOLO(MODEL_PATH)


def resize_image(image, max_dimension=1280):
    height, width = image.shape[:2]
    if max(height, width) > max_dimension:
        scale = max_dimension / max(height, width)
        image = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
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
    cv2.drawContours(contour_image, contours, -1, (40, 150, 90), 2)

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
            "bounding_box": {
                "x1": x1, "y1": y1, "x2": x2, "y2": y2
            },
        })

    return detections, result.plot()


def build_report(image_name, detections):
    counts = dict(Counter(d["damage"] for d in detections))
    average_confidence = (
        sum(d["confidence"] for d in detections) / len(detections)
        if detections else 0
    )
    return {
        "project": "AutoInspect AI",
        "inspection_id": datetime.now().strftime("AI-%Y%m%d-%H%M%S"),
        "image": image_name,
        "inspection_time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "inspection_status": (
            "Needs Inspection" if detections else "No Damage Detected by AI"
        ),
        "total_detections": len(detections),
        "damage_categories": counts,
        "average_confidence": round(average_confidence, 4),
        "detections": detections,
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div style='font-family:Manrope;font-size:15px;font-weight:800;"
        "letter-spacing:1.2px;color:#1b2230'>"
        "<span style='color:#3157c8'>■</span> AUTOINSPECT AI</div>",
        unsafe_allow_html=True,
    )
    st.caption("VEHICLE INSPECTION WORKSPACE")
    st.divider()

    st.markdown("**Inspection settings**")
    confidence = st.slider(
        "Detection confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05,
        help="Higher values filter weaker predictions but may miss subtle damage.",
    )
    st.caption("Model inference runs locally on CPU.")
    st.divider()

    st.markdown("**System configuration**")
    st.markdown(
        "<div style='font-size:13px;line-height:1.9;color:#596170'>"
        "Detection model&nbsp;&nbsp; <b>YOLOv8</b><br>"
        "Image processing&nbsp;&nbsp; <b>OpenCV</b><br>"
        "Inference device&nbsp;&nbsp; <b>CPU</b>"
        "</div>",
        unsafe_allow_html=True,
    )
    # Sidebar footer removed for a cleaner layout.


# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown(
    "<div class='topline'>"
    "<div class='brand'><span class='brand-mark'></span>AUTOINSPECT AI</div>"
    "<div class='eyebrow'>COMPUTER VISION / INSPECTION MODULE</div>"
    "</div>",
    unsafe_allow_html=True,
)

st.markdown("<div class='eyebrow'>INSPECTION WORKSPACE</div>", unsafe_allow_html=True)
st.title("Vehicle damage assessment")
st.markdown(
    "<div class='muted-copy'>Upload a vehicle photograph to identify and review "
    "potential exterior damage.</div>",
    unsafe_allow_html=True,
)
st.write("")


# --------------------------------------------------
# MAIN LAYOUT
# --------------------------------------------------
upload_col, preview_col, details_col = st.columns(
    [0.95, 2.15, 1.0], gap="large"
)

with upload_col:
    with st.container(border=True):
        st.markdown("<div class='eyebrow'>01 / SOURCE IMAGE</div>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'>Vehicle photo</div>", unsafe_allow_html=True)
        st.caption("Upload a clear image of the vehicle exterior.")
        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed",
        )

    with st.container(border=True):
        st.markdown("<div class='eyebrow'>WORKFLOW</div>", unsafe_allow_html=True)
        st.markdown(
            "**01** &nbsp; Upload image<br><br>"
            "**02** &nbsp; Run AI assessment<br><br>"
            "**03** &nbsp; Review detections<br><br>"
            "**04** &nbsp; Export report",
            unsafe_allow_html=True,
        )

with preview_col:
    with st.container(border=True):
        st.markdown("<div class='eyebrow'>02 / VISUAL ASSESSMENT</div>", unsafe_allow_html=True)
        st.markdown("<div class='panel-title'>Image analysis</div>", unsafe_allow_html=True)

        image = None
        image_key = None

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            image_key = f"{uploaded_file.name}-{len(file_bytes)}"
            raw = np.frombuffer(file_bytes, np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)

            if image is None:
                st.error("Unable to read this image. Please upload a valid image.")
                st.stop()

            preview = resize_image(image.copy())
            st.image(
                cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )
            st.caption(f"{uploaded_file.name} · {image.shape[1]} × {image.shape[0]} px")

            run_clicked = st.button(
                "Run damage assessment",
                type="primary",
                use_container_width=True,
            )

            if run_clicked:
                try:
                    with st.spinner("Loading inspection model and analysing image..."):
                        # Load model only after the user starts an inspection.
                        model = load_model()
                        processed = process_image(image)
                        detections, annotated = detect_damage(
                            model, processed["original"], confidence
                        )
                        report = build_report(uploaded_file.name, detections)

                    st.session_state["inspection_result"] = {
                        "image_key": image_key,
                        "image_name": uploaded_file.name,
                        "processed": processed,
                        "detections": detections,
                        "annotated": annotated,
                        "report": report,
                    }
                except Exception as exc:
                    st.error(f"Inspection failed: {exc}")

        else:
            st.markdown(
                "<div style='min-height:290px;display:flex;align-items:center;"
                "justify-content:center;text-align:center;background:#f8f9fb;"
                "border:1px dashed #d5d9e1;border-radius:10px;padding:24px'>"
                "<div><div style='font-size:28px;color:#a2a9b5'>＋</div>"
                "<div style='font-weight:700;color:#343b48'>No image selected</div>"
                "<div style='font-size:12px;color:#858d9b;margin-top:5px'>"
                "Choose a vehicle photograph to begin</div></div></div>",
                unsafe_allow_html=True,
            )

    result_data = st.session_state.get("inspection_result")
    if (
        result_data
        and image_key
        and result_data.get("image_key") == image_key
    ):
        detections = result_data["detections"]
        processed = result_data["processed"]
        annotated = result_data["annotated"]
        report = result_data["report"]

        st.write("")
        st.markdown("### Inspection results")

        if detections:
            st.warning(
                f"{len(detections)} potential damage area(s) flagged. "
                "Manual review is recommended."
            )
        else:
            st.success("No damage detected by AI at the selected confidence threshold.")

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Detected areas", len(detections))
        metric2.metric("Damage categories", len(report["damage_categories"]))
        metric3.metric("Average confidence", f'{report["average_confidence"]:.1%}')

        original_col, detected_col = st.columns(2, gap="medium")
        with original_col:
            st.markdown("**Original image**")
            st.image(
                cv2.cvtColor(processed["original"], cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )
        with detected_col:
            st.markdown("**Detection overlay**")
            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )

        st.markdown("#### Detection details")
        if detections:
            st.dataframe(
                [{
                    "Damage type": d["damage"],
                    "Confidence": f'{d["confidence"]:.1%}',
                    "Bounding box": (
                        f'{d["bounding_box"]["x1"]}, {d["bounding_box"]["y1"]}, '
                        f'{d["bounding_box"]["x2"]}, {d["bounding_box"]["y2"]}'
                    ),
                } for d in detections],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "No detections were found above the selected threshold. "
                "This does not guarantee that the vehicle is damage-free."
            )

        with st.expander("OpenCV image processing details"):
            tabs = st.tabs(["Grayscale", "Gaussian blur", "Canny edges", "Contours"])
            tabs[0].image(processed["grayscale"], use_container_width=True)
            tabs[1].image(processed["blurred"], use_container_width=True)
            tabs[2].image(processed["edges"], use_container_width=True)
            tabs[3].image(
                cv2.cvtColor(processed["contours"], cv2.COLOR_BGR2RGB),
                caption=f'Contours found: {processed["contour_count"]}',
                use_container_width=True,
            )

with details_col:
    result_data = st.session_state.get("inspection_result")
    if (
        result_data
        and uploaded_file is not None
        and result_data.get("image_key") == image_key
    ):
        report = result_data["report"]
        with st.container(border=True):
            st.markdown("<div class='eyebrow'>CURRENT INSPECTION</div>", unsafe_allow_html=True)
            st.markdown(f"**{report['inspection_id']}**")
            if report["total_detections"]:
                st.markdown(
                    "<span class='status-warning'>REVIEW REQUIRED</span>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<span class='status-ok'>NO AI DETECTIONS</span>",
                    unsafe_allow_html=True,
                )
            st.write("")
            st.caption("SOURCE IMAGE")
            st.markdown(f"**{report['image']}**")
            st.caption("TOTAL FLAGGED AREAS")
            st.markdown(
                f"<div style='font-size:30px;font-weight:800;color:#1b2230;"
                f"font-family:Manrope'>{report['total_detections']}</div>",
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download JSON report",
                data=json.dumps(report, indent=2),
                file_name="autoinspect_report.json",
                mime="application/json",
                use_container_width=True,
            )
            ok, encoded = cv2.imencode(".jpg", result_data["annotated"])
            if ok:
                st.download_button(
                    "Download annotated image",
                    data=encoded.tobytes(),
                    file_name="autoinspect_annotated.jpg",
                    mime="image/jpeg",
                    use_container_width=True,
                )
    else:
        with st.container(border=True):
            st.markdown("<div class='eyebrow'>CURRENT INSPECTION</div>", unsafe_allow_html=True)
            st.caption("Inspection summary will appear here after analysis.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption(DISCLAIMER)
