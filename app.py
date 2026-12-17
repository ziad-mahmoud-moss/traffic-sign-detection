from pathlib import Path
from io import BytesIO
import hashlib
import json
import threading
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import torch
from ultralytics import YOLO

from video_processing import process_video

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
DETECTION_COLUMNS = ["class_name", "confidence", "x1", "y1", "x2", "y2"]

st.set_page_config(page_title="Traffic Sign Detection", page_icon="🚦", layout="wide")
st.markdown(
    """<style>
    .block-container {max-width:1440px; padding-top:2rem; padding-bottom:2rem;}
    h1 {letter-spacing:-1.6px; font-weight:800;}
    [data-testid="stMetric"] {background:white; padding:18px 20px; border-radius:14px;
      border:1px solid #DEE4EE; border-top:3px solid #D89018;}
    [data-testid="stMetricLabel"] {color:#5E6C82;}
    [data-testid="stMetricValue"] {color:#142138;}
    .stButton > button {border-radius:9px; font-weight:650;}
    [data-testid="stTabs"] button {font-weight:600;}
    </style>""",
    unsafe_allow_html=True,
)


def read_json(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


@st.cache_data(show_spinner=False)
def weight_hash(path, modified_ns):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@st.cache_resource(show_spinner="Loading detector…")
def load_detector(path, modified_ns, device):
    return YOLO(path, task="detect"), threading.Lock()


def detection_rows(result):
    boxes = result.boxes
    coordinates = boxes.xyxy.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    scores = boxes.conf.cpu().numpy()
    return [
        {
            "class_name": result.names[int(class_id)],
            "confidence": float(score),
            "x1": float(box[0]), "y1": float(box[1]),
            "x2": float(box[2]), "y2": float(box[3]),
        }
        for class_id, score, box in zip(classes, scores, coordinates)
    ]


def image_bytes(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


try:
    report = read_json(OUTPUTS / "test_metrics.json")
    settings = report.get("selection") or read_json(OUTPUTS / "selected_config.json")
except (OSError, ValueError) as error:
    st.error(f"Could not read the project settings: {error}")
    st.stop()

image_size = int(settings.get("imgsz", 960))
default_confidence = float(settings.get("confidence", 0.5))
pt_path = MODELS / "traffic_signs.pt"
onnx_path = MODELS / "traffic_signs.onnx"
backends = {}
if pt_path.exists():
    backends["PyTorch"] = pt_path
if onnx_path.exists():
    backends["ONNX Runtime"] = onnx_path

with st.sidebar:
    st.title("🚦 Detection settings")
    st.caption("YOLOv8 · GTSDB")
    if not backends:
        st.error("Place traffic_signs.pt or traffic_signs.onnx inside models/.")
        st.stop()
    backend = st.selectbox("Model backend", list(backends))
    if backend == "PyTorch" and torch.cuda.is_available():
        device_choice = st.radio("Run on", ["GPU", "CPU"], horizontal=True)
        device = 0 if device_choice == "GPU" else "cpu"
    else:
        device = "cpu"
    confidence = st.slider("Confidence threshold", 0.05, 0.95, default_confidence, 0.05)
    show_confidence = st.checkbox("Show confidence on boxes", value=True)
    st.divider()
    st.write(f"**Input size:** {image_size} × {image_size}")
    st.write("**Precision:** FP32")
    st.write("**NMS IoU:** 0.70")
    st.caption("Image size follows the configuration selected during validation.")

model_path = backends[backend]
model_mtime = model_path.stat().st_mtime_ns
try:
    detector, prediction_lock = load_detector(str(model_path), model_mtime, str(device))
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()


def predict(source):
    with prediction_lock:
        if device != "cpu":
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = detector.predict(
            source, imgsz=image_size, device=device, half=False, rect=False,
            conf=confidence, iou=0.7, max_det=100, verbose=False,
        )[0]
        if device != "cpu":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        annotated = result.plot(line_width=2, conf=show_confidence)
        rows = detection_rows(result)
    return annotated, rows, elapsed


reference_matches = False
if report and pt_path.exists() and report.get("checkpoint_sha256"):
    reference_matches = (
        weight_hash(str(pt_path), pt_path.stat().st_mtime_ns) == report["checkpoint_sha256"]
    )

st.caption("COMPUTER VISION  /  OBJECT DETECTION")
st.title("Traffic Sign Detection")
st.write("Inspect traffic signs in road images and video clips.")

if reference_matches:
    values = report.get("ultralytics", {})
    columns = st.columns(4)
    columns[0].metric("Test mAP@50", f"{values['map50']:.1%}")
    columns[1].metric("Test mAP@50–95", f"{values['map50_95']:.1%}")
    columns[2].metric("Sign classes", len(settings.get("classes", [])))
    columns[3].metric("Selected image size", image_size)
    st.caption(
        "Saved test results for the PyTorch checkpoint. "
        "The confidence slider changes this demo's detections; it does not recalculate the test metrics."
    )
elif report:
    st.info("The saved test report could not be matched to models/traffic_signs.pt. Reference scores are hidden.")

image_tab, video_tab, results_tab = st.tabs(["Image detection", "Video detection", "Evaluation"])
parameter_key = (str(model_path), model_mtime, str(device), image_size, confidence, show_confidence)

with image_tab:
    st.subheader("Analyze a road image")
    image_source = st.radio("Image source", ["Upload image", "Camera snapshot"], horizontal=True)
    if image_source == "Upload image":
        uploaded_image = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp", "ppm"], key="image_upload")
    else:
        uploaded_image = st.camera_input("Take a photo")
    if uploaded_image is not None:
        data = uploaded_image.getvalue()
        current_key = (hashlib.sha256(data).hexdigest(), parameter_key)
        try:
            with Image.open(BytesIO(data)) as original:
                if original.width * original.height > 25_000_000:
                    raise ValueError("Choose an image smaller than 25 megapixels.")
                source_image = ImageOps.exif_transpose(original).convert("RGB")
            if st.button("Detect signs", type="primary", key="detect_image"):
                with st.spinner("Analyzing image…"):
                    annotated, rows, elapsed = predict(source_image)
                st.session_state["image_result"] = {
                    "key": current_key, "image": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    "rows": rows, "elapsed": elapsed,
                }
            saved = st.session_state.get("image_result")
            if saved and saved["key"] == current_key:
                left, right = st.columns(2)
                left.image(source_image, caption="Original", width="stretch")
                right.image(saved["image"], caption="Detected signs", width="stretch")
                a, b, c = st.columns(3)
                a.metric("Detections", len(saved["rows"]))
                b.metric("Prediction time", f"{saved['elapsed'] * 1000:.1f} ms")
                c.metric("Confidence threshold", f"{confidence:.2f}")
                st.caption("Single-image timing includes model preparation on the first call; drawing and display are excluded.")
                table = pd.DataFrame(saved["rows"], columns=DETECTION_COLUMNS)
                if table.empty:
                    st.info("No signs exceeded the selected confidence threshold.")
                else:
                    st.dataframe(table, width="stretch", hide_index=True)
                st.download_button("Download annotated image", image_bytes(saved["image"]),
                                   file_name="traffic_signs.png", mime="image/png")
                st.download_button("Download detections CSV", table.to_csv(index=False).encode(),
                                   file_name="image_detections.csv", mime="text/csv")
            else:
                st.image(source_image, caption="Ready for detection", width="stretch")
        except Exception as error:
            st.error(str(error))
    else:
        st.info("Upload a road scene or take a camera snapshot to begin.")

with video_tab:
    st.subheader("Analyze a video clip")
    uploaded_video = st.file_uploader("Choose a video", type=["mp4", "mov", "avi"], key="video_upload")
    seconds = st.slider("Maximum seconds to process", 5, 60, 10, 5)
    st.caption("Consecutive frames are analyzed. The exported clip keeps the source frame rate and its original audio when available.")
    if uploaded_video is not None:
        if uploaded_video.size > 100 * 1024**2:
            st.error("Choose a video smaller than 100 MB.")
        else:
            video_data = uploaded_video.getvalue()
            current_key = (hashlib.sha256(video_data).hexdigest(), parameter_key, seconds)
            if st.button("Process video", type="primary", key="detect_video"):
                progress = st.progress(0.0)
                preview = st.empty()

                def update_progress(value, frame):
                    progress.progress(min(value, 1.0))
                    preview.image(frame, channels="BGR", width="stretch")

                try:
                    with st.spinner("Processing and encoding clip…"):
                        result = process_video(video_data, Path(uploaded_video.name).suffix,
                                               predict, seconds, update_progress)
                    result["key"] = current_key
                    st.session_state["video_result"] = result
                    progress.progress(1.0)
                except Exception as error:
                    st.error(str(error))
                finally:
                    preview.empty()
            saved = st.session_state.get("video_result")
            if saved and saved["key"] == current_key:
                st.video(saved["video"], format="video/mp4")
                a, b, c = st.columns(3)
                a.metric("Processed frames", saved["frames"])
                b.metric("Processing throughput", f"{saved['processing_fps']:.1f} FPS")
                c.metric("Clip duration", f"{saved['duration']:.1f} s")
                st.caption(
                    f"Source video: {saved['source_fps']:.2f} FPS. Processing throughput includes "
                    "frame reading, prediction, drawing and writing; final H.264 encoding is excluded. "
                    "Detections across frames can include repeated sightings of the same sign."
                )
                table = pd.DataFrame(saved["detections"], columns=["frame", "time_seconds", *DETECTION_COLUMNS])
                st.download_button("Download annotated video", saved["video"], file_name="traffic_signs_video.mp4", mime="video/mp4")
                st.download_button("Download video detections CSV", table.to_csv(index=False).encode(),
                                   file_name="video_detections.csv", mime="text/csv")
                if not table.empty:
                    st.dataframe(table.head(100), width="stretch", hide_index=True)

with results_tab:
    st.subheader("Saved model evaluation")
    if reference_matches:
        point = report["operating_point"]
        st.caption(f"PyTorch test evaluation · confidence {point['confidence']:.2f} · matching IoU {point['match_iou']:.2f} · image size {image_size}")
        a, b, c = st.columns(3)
        a.metric("Precision", f"{point['precision']:.1%}")
        b.metric("Recall", f"{point['recall']:.1%}")
        c.metric("F1", f"{point['f1']:.1%}")
        st.dataframe(pd.DataFrame({"Result": ["True positives", "False positives", "False negatives"],
                                  "Count": [point['tp'], point['fp'], point['fn']]}),
                     width="stretch", hide_index=True)
        st.caption("These operating-point metrics use class-aware, one-to-one matching. They differ from the summary precision/recall used internally by the AP evaluator.")
        st.download_button("Download test metrics JSON", json.dumps(report, indent=2).encode(),
                           file_name="test_metrics.json", mime="application/json")
    else:
        st.info("Place the matching test_metrics.json inside outputs/ to display the reference evaluation.")
    comparison_path = OUTPUTS / "input_size_comparison.csv"
    if comparison_path.exists():
        st.write("**Validation: input-size comparison**")
        st.dataframe(pd.read_csv(comparison_path), width="stretch", hide_index=True)
    class_path = OUTPUTS / "test_per_class_metrics.csv"
    if class_path.exists():
        with st.expander("Per-class test results"):
            st.dataframe(pd.read_csv(class_path), width="stretch", hide_index=True)
    st.caption("GTSDB experiment with 43 detailed labels. Rare classes and near-duplicate scenes limit generalization. ONNX inference is available, while displayed test scores belong to the PyTorch evaluation.")
