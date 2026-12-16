"""EagleOne's YOLOv3 inference engine."""
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent / "Yolo"


class EagleOne:
    def __init__(self):
        self.labels = (ASSETS / "coco.names").read_text().splitlines()
        self.network = cv2.dnn.readNetFromDarknet(
            str(ASSETS / "yolov3.cfg"), str(ASSETS / "yolov3.weights")
        )
        self.layers = self.network.getUnconnectedOutLayersNames()
        self.lock = Lock()

    def detect(self, encoded_frame, threshold):
        frame = cv2.imdecode(np.frombuffer(encoded_frame, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode the camera frame")
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255, (416, 416), swapRB=True)
        with self.lock:
            self.network.setInput(blob)
            outputs = self.network.forward(self.layers)

        groups = {}
        for layer in outputs:
            for row in layer:
                class_id = int(row[5:].argmax())
                score = float(row[5 + class_id])
                if score < threshold:
                    continue
                x, y, w, h = (row[:4] * [width, height, width, height]).tolist()
                left, top = max(0, round(x - w / 2)), max(0, round(y - h / 2))
                right = min(width, round(x + w / 2))
                bottom = min(height, round(y + h / 2))
                if right > left and bottom > top:
                    groups.setdefault(class_id, []).append(([left, top, right - left, bottom - top], score))

        detections = []
        for class_id, candidates in groups.items():
            boxes, scores = map(list, zip(*candidates))
            indices = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.45)
            for index in list(indices):
                detections.append(dict(zip(("bbox", "score"), candidates[index]), **{"class": self.labels[class_id]}))
        return sorted(detections, key=lambda detection: detection["score"], reverse=True)[:40]
