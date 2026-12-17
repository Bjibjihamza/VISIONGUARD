"""YOLOv3 license plate detector (original MLPDR pipeline, OpenCV DNN)."""
from pathlib import Path

import cv2
import numpy as np

CLASSES_PATH = Path(__file__).resolve().parent / "classes-detection.names"

# Original pipeline parameters, unchanged.
INPUT_SIZE = (320, 320)
SCORE_THRESHOLD = 0.3
NMS_SCORE_THRESHOLD = 0.1
NMS_IOU_THRESHOLD = 0.1
CROP_SIZE = (470, 110)


class PlateDetector:
    def load_model(self, weight_path, cfg_path):
        self.net = cv2.dnn.readNet(str(weight_path), str(cfg_path))
        self.classes = CLASSES_PATH.read_text(encoding="utf-8").split()
        self.output_layers = list(self.net.getUnconnectedOutLayersNames())

    def detect_plates(self, img):
        blob = cv2.dnn.blobFromImage(img, scalefactor=0.00392, size=INPUT_SIZE,
                                     mean=(0, 0, 0), swapRB=True, crop=False)
        self.net.setInput(blob)
        return blob, self.net.forward(self.output_layers)

    def get_boxes(self, outputs, width, height, threshold=SCORE_THRESHOLD):
        boxes, confidences, class_ids = [], [], []
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence > threshold:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    boxes.append([int(center_x - w / 2), int(center_y - h / 2), w, h])
                    confidences.append(confidence)
                    class_ids.append(class_id)
        return boxes, confidences, class_ids

    def find_plates(self, img):
        """Return (plates, stats): plates kept after NMS (clipped box, model score, resized crop)
        and the number of raw candidates above the score threshold."""
        height, width = img.shape[:2]
        _, outputs = self.detect_plates(img)
        boxes, confidences, _ = self.get_boxes(outputs, width, height)
        if not boxes:
            return [], {"candidates": 0, "kept": 0}
        keep = np.asarray(cv2.dnn.NMSBoxes(boxes, confidences, NMS_SCORE_THRESHOLD,
                                           NMS_IOU_THRESHOLD)).reshape(-1)
        plates = []
        for i in sorted(keep.tolist(), key=lambda k: boxes[k][0]):
            x, y, w, h = boxes[i]
            left, top = max(0, x), max(0, y)
            right, bottom = min(width, x + w), min(height, y + h)
            if right <= left or bottom <= top:
                continue
            raw = img[top:bottom, left:right]
            plates.append({
                "box": [left, top, right - left, bottom - top],
                "confidence": confidences[i],
                "crop": cv2.resize(raw, dsize=CROP_SIZE),  # input of the YOLOv3 character model
                "raw_crop": raw.copy(),                    # original resolution
            })
        return plates, {"candidates": len(boxes), "kept": len(plates)}
