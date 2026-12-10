"""Lightweight YOLOv8 inference using ONNX Runtime (no PyTorch / ultralytics needed)."""
import ast
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class YoloOnnx:
    def __init__(self, model_path, default_size=640):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.h = h if isinstance(h, int) else default_size
        self.w = w if isinstance(w, int) else default_size

        meta = self.session.get_modelmeta().custom_metadata_map
        if "names" in meta:
            self.names = {int(k): v for k, v in ast.literal_eval(meta["names"]).items()}
        else:
            self.names = {}

    def _letterbox(self, img):
        h0, w0 = img.shape[:2]
        r = min(self.h / h0, self.w / w0)
        nh, nw = round(h0 * r), round(w0 * r)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (self.h - nh) // 2, (self.w - nw) // 2
        canvas = np.full((self.h, self.w, 3), 114, dtype=np.uint8)
        canvas[top : top + nh, left : left + nw] = resized
        return canvas, r, left, top

    def predict(self, bgr, conf=0.25, iou=0.45):
        """bgr: HxWx3 uint8 image. Returns (boxes[x1,y1,x2,y2], scores, class_ids)."""
        h0, w0 = bgr.shape[:2]
        canvas, r, left, top = self._letterbox(bgr)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.w, self.h), swapRB=True)
        out = self.session.run(None, {self.input_name: blob})[0][0].T  # (N, 4+nc)

        scores_all = out[:, 4:]
        cls = scores_all.argmax(axis=1)
        scores = scores_all.max(axis=1)
        keep = scores >= conf
        out, cls, scores = out[keep], cls[keep], scores[keep]
        if len(out) == 0:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        x1 = np.clip((cx - bw / 2 - left) / r, 0, w0)
        y1 = np.clip((cy - bh / 2 - top) / r, 0, h0)
        x2 = np.clip((cx + bw / 2 - left) / r, 0, w0)
        y2 = np.clip((cy + bh / 2 - top) / r, 0, h0)
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        # class-aware NMS: shift boxes of different classes apart
        shifted = boxes + cls[:, None] * 10000.0
        xywh = np.stack(
            [shifted[:, 0], shifted[:, 1], shifted[:, 2] - shifted[:, 0], shifted[:, 3] - shifted[:, 1]],
            axis=1,
        )
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou)
        idx = np.array(idx).flatten().astype(int)
        return boxes[idx], scores[idx], cls[idx]

    def draw(self, bgr, boxes, scores, cls):
        img = bgr.copy()
        for (x1, y1, x2, y2), s, c in zip(boxes, scores, cls):
            color = _color(int(c))
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, p1, p2, color, 2)
            label = f"{self.names.get(int(c), int(c))} {s:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(p1[1], th + 4)
            cv2.rectangle(img, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty), color, -1)
            cv2.putText(img, label, (p1[0] + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img


def _color(i):
    rng = np.random.RandomState(i * 7 + 3)
    return tuple(int(v) for v in rng.randint(40, 220, 3))