# 🚦 RoadSense AI

**Traffic Object & Sign Detection using YOLOv8**

RoadSense AI detects vehicles, pedestrians, traffic lights, traffic signs and speed limits (23 classes) using a fine-tuned **YOLOv8n** model. The model is exported to **ONNX** and served through a lightweight **Streamlit** app that runs on a normal CPU laptop, with no PyTorch or GPU needed at inference time.

🔗 **Live Demo:** _add your Streamlit Cloud link here_

---

## Demo

| Daytime car | Night-time car | Night-time truck |
|---|---|---|
| ![Car detection](assets/demo_car.png) | ![Night car detection](assets/demo_night_car.png) | ![Truck detection](assets/demo_truck.png) |

---

## Features

- 🖼️ **Image detection** with bounding boxes, class labels and confidence scores
- 🎬 **Video detection** with an annotated output video (first 200 frames)
- 📷 **Camera input** for quick live snapshots
- 🎚️ Adjustable **confidence** and **IoU** thresholds
- ⚠️ A simple **red-light alert**: shown only when a confident red light and a confident vehicle appear together. It is a heuristic, not a confirmed violation detector.
- ⚡ **CPU-only inference** with ONNX Runtime (no PyTorch needed to run the app)

---

## Model & Training

| Item | Details |
|---|---|
| Base model | `yolov8n.pt` (Ultralytics) |
| Training | 20 epochs, `imgsz=640`, `batch=16`, AMP, Kaggle Tesla T4 |
| Dataset | Traffic Violation Detection Dataset (Kaggle), 23 classes |
| Split | 5,254 train / 1,470 validation images |
| Deployment format | ONNX (`models/best.onnx`) |

### Validation results (`best.pt`)

| Precision | Recall | mAP50 | mAP50-95 | Inference (Tesla T4) |
|:---:|:---:|:---:|:---:|:---:|
| 0.886 | 0.863 | **0.913** | **0.782** | ~3.9 ms / image |

Strongest classes include `stop sign` (0.995 mAP50) and `speed limit 100` (0.992 mAP50). Larger vehicles and signals (`truck`, `bus`, `motorcycle`, `red light`) have room to improve with longer training or a larger YOLO variant.

---

## Classes (23)

- **Road users:** person, car, truck, bus, motorcycle
- **Traffic lights:** red light, green light
- **Signs:** stop sign, no entry, no overtaking, no left turn, no right turn, no stopping, no u-turn
- **Speed limits:** 20, 30, 40, 50, 60, 70, 80, 100, 120

---

## Tech Stack

Python · YOLOv8 (Ultralytics) · ONNX Runtime · OpenCV · NumPy · Streamlit

---

## Project Structure

```
roadsense-ai/
├── app.py              # Streamlit app (image, video, camera)
├── detector.py         # Lightweight ONNX Runtime YOLOv8 inference + NMS
├── requirements.txt
├── README.md
├── assets/             # README screenshots
└── models/
    └── best.onnx       # Exported model
```

---

## Run Locally

```bash
git clone https://github.com/sakshi-chaudhary91/roadsense-ai.git
cd roadsense-ai

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### Export your own model (optional)

If you retrain the model, export it to ONNX once (this needs `ultralytics`, only for the export step):

```python
from ultralytics import YOLO
YOLO("runs/detect/train/weights/best.pt").export(format="onnx", imgsz=640)
```

Place the generated `best.onnx` in `models/`.

---

## How It Works

1. The image is resized with letterboxing to 640×640 and normalised.
2. ONNX Runtime runs the YOLOv8n model on CPU, giving an output of shape `(1, 27, 8400)` (4 box values + 23 class scores for 8,400 candidate boxes).
3. Candidates below the confidence threshold are dropped, boxes are mapped back to the original image size, and class-aware NMS removes duplicates.
4. Boxes, labels and per-class counts are shown in the Streamlit UI.

---

## Limitations

- The dataset consists of **cropped traffic-object images**, so the model works best on close-ups of vehicles, signals and signs. Full road scenes with many small objects may give fewer detections.
- The red-light alert is a **simple heuristic** (red light plus vehicle in frame). It does not track vehicles or stop lines, so it cannot confirm a real violation.
- Video demo processing is limited to the first 200 frames to stay fast on CPU.

## Future Work

- Fine-tune on full-frame road scenes (for example BDD100K full images) for better real-world performance
- Add object tracking and stop-line logic for real violation detection
- Try larger YOLO variants (`yolov8s`/`m`) for the weaker classes

---

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Traffic Violation Detection Dataset on Kaggle (by `guisahanes`)

## Author

**Sakshi Chaudhary** · [GitHub](https://github.com/sakshi-chaudhary91)