import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from detector import YoloOnnx

MODEL_PATH = Path(__file__).parent / "models" / "best.onnx"
VEHICLES = {"car", "truck", "bus", "motorcycle"}
ALERT_MIN_CONF = 0.50  # alert only uses confident detections, to avoid false alarms
MAX_VIDEO_FRAMES = 200  # keeps video processing quick on a normal laptop

st.set_page_config(page_title="RoadSense AI", page_icon="🚦", layout="wide")


@st.cache_resource
def load_model():
    return YoloOnnx(MODEL_PATH)


def summarize(model, cls):
    counts = {}
    for c in cls:
        name = model.names.get(int(c), str(int(c)))
        counts[name] = counts.get(name, 0) + 1
    return counts


def red_light_alert(model, scores, cls):
    """True if a confident red light AND a confident vehicle are both present."""
    red, veh = False, False
    for sc, c in zip(scores, cls):
        name = model.names.get(int(c))
        if name == "red light" and sc >= ALERT_MIN_CONF - 0.1:
            red = True
        elif name in VEHICLES and sc >= ALERT_MIN_CONF:
            veh = True
    return red and veh


def show_summary(counts, alert=False):
    if not counts:
        st.info("No objects detected. Try lowering the confidence threshold.")
        return
    st.subheader("Detections")
    # plain text instead of st.dataframe (avoids pandas, which some locked-down PCs block)
    st.markdown("\n".join(f"- **{k}**: {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1])))
    # Simple heuristic alert (not a confirmed violation detector)
    if alert:
        st.warning(
            "⚠️ Red light detected with vehicles in the scene. "
            "Possible red-light situation (heuristic only, not a confirmed violation)."
        )


def detect_rgb_image(model, pil_img, conf, iou):
    bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    boxes, scores, cls = model.predict(bgr, conf=conf, iou=iou)
    annotated = cv2.cvtColor(model.draw(bgr, boxes, scores, cls), cv2.COLOR_BGR2RGB)
    return annotated, summarize(model, cls), red_light_alert(model, scores, cls)


def reencode_h264(src, dst):
    """Browsers can't play OpenCV's mp4v output, so re-encode to H.264."""
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg, "-y", "-i", src, "-vcodec", "libx264", "-pix_fmt", "yuv420p", dst],
            check=True,
            capture_output=True,
        )
        return dst
    except Exception:
        return src


def detect_video(model, video_bytes, conf, iou, progress):
    in_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    Path(in_path).write_bytes(video_bytes)
    cap = cv2.VideoCapture(in_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or MAX_VIDEO_FRAMES, MAX_VIDEO_FRAMES)

    raw_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    peak, frames = {}, 0
    while frames < MAX_VIDEO_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        boxes, scores, cls = model.predict(frame, conf=conf, iou=iou)
        writer.write(model.draw(frame, boxes, scores, cls))
        for k, v in summarize(model, cls).items():
            peak[k] = max(peak.get(k, 0), v)
        frames += 1
        progress.progress(min(frames / max(total, 1), 1.0))
    cap.release()
    writer.release()

    final_path = reencode_h264(raw_path, raw_path.replace(".mp4", "_h264.mp4"))
    return final_path, peak, frames


# ---------------- UI ----------------
st.title("🚦 RoadSense AI")
st.caption(
    "Traffic Object & Sign Detection using YOLOv8n. Detects 23 classes: vehicles, pedestrians, traffic lights, stop/no-entry signs and speed limits. "
    "Validation: mAP50 0.913 | mAP50-95 0.782 | Precision 0.886 | Recall 0.863"
)

st.info(
    "ℹ️ The model was trained on cropped traffic-object images, so it works best on close-ups of "
    "vehicles, signals and signs. Full road scenes with many small objects may give fewer detections."
)

if not MODEL_PATH.exists():
    st.error("Model file not found. Place your exported model at `models/best.onnx`.")
    st.stop()

model = load_model()

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU threshold", 0.10, 0.90, 0.45, 0.05)
    with st.expander("Classes the model knows"):
        st.write(", ".join(model.names.values()))

tab_img, tab_vid, tab_cam = st.tabs(["🖼️ Image", "🎬 Video", "📷 Camera"])

with tab_img:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="img")
    if up:
        img = Image.open(up)
        annotated, counts, alert = detect_rgb_image(model, img, conf, iou)
        c1, c2 = st.columns(2)
        c1.image(img, caption="Input", use_container_width=True)
        c2.image(annotated, caption="Detections", use_container_width=True)
        show_summary(counts, alert)

with tab_vid:
    st.caption(f"Only the first {MAX_VIDEO_FRAMES} frames are processed to keep the demo fast.")
    vup = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"], key="vid")
    if vup and st.button("Run detection on video", type="primary"):
        bar = st.progress(0.0, text="Processing video...")
        out_path, peak, n = detect_video(model, vup.read(), conf, iou, bar)
        bar.empty()
        st.success(f"Processed {n} frames.")
        st.video(out_path)
        with open(out_path, "rb") as f:
            st.download_button("Download result", f, file_name="detections.mp4", mime="video/mp4")
        if peak:
            st.subheader("Max objects seen in a single frame")
            st.markdown("\n".join(f"- **{k}**: {v}" for k, v in sorted(peak.items())))

with tab_cam:
    shot = st.camera_input("Take a photo")
    if shot:
        annotated, counts, alert = detect_rgb_image(model, Image.open(shot), conf, iou)
        st.image(annotated, caption="Detections", use_container_width=True)
        show_summary(counts, alert)