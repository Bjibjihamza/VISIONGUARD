"""YOLOv3 character recognizer for Moroccan plates (original MLPDR pipeline)."""
from pathlib import Path

import cv2
import numpy as np

CLASSES_PATH = Path(__file__).resolve().parent / "classes-ocr.names"

INPUT_SIZE = (320, 320)
SCORE_THRESHOLD = 0.3
NMS_SCORE_THRESHOLD = 0.1
NMS_IOU_THRESHOLD = 0.1

# Model class tokens -> Unicode. Whole tokens are mapped ("waw", "ch" are single classes).
ARABIC_CHARS = {
    "a": "أ", "b": "ب", "waw": "و", "w": "و",
    "d": "د", "h": "ه", "ch": "ش",
}


class PlateReader:
    ARABIC_CHARS = ARABIC_CHARS

    def load_model(self, weight_path, cfg_path):
        self.net = cv2.dnn.readNet(str(weight_path), str(cfg_path))
        self.classes = CLASSES_PATH.read_text(encoding="utf-8").split()
        self.output_layers = list(self.net.getUnconnectedOutLayersNames())

    def read_plate(self, img):
        blob = cv2.dnn.blobFromImage(img, scalefactor=0.00392, size=INPUT_SIZE,
                                     mean=(0, 0, 0), swapRB=True, crop=False)
        self.net.setInput(blob)
        return blob, self.net.forward(self.output_layers)

    def get_boxes(self, outputs, width, height, threshold=SCORE_THRESHOLD):
        boxes, confidences, class_ids = [], [], []
        for output in outputs:
            for detect in output:
                scores = detect[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence > threshold:
                    center_x = int(detect[0] * width)
                    center_y = int(detect[1] * height)
                    w = int(detect[2] * width)
                    h = int(detect[3] * height)
                    boxes.append([int(center_x - w / 2), int(center_y - h / 2), w, h])
                    confidences.append(confidence)
                    class_ids.append(class_id)
        return boxes, confidences, class_ids

    def recognize(self, plate_img):
        """Return (characters, text, candidates): characters sorted left to right, plate text,
        and the number of raw character candidates before NMS.

        The text format is the original one: digits, then " | <arabic> | ", then digits.
        """
        height, width = plate_img.shape[:2]
        _, outputs = self.read_plate(plate_img)
        boxes, confidences, class_ids = self.get_boxes(outputs, width, height)
        characters = []
        if boxes:
            keep = np.asarray(cv2.dnn.NMSBoxes(boxes, confidences, NMS_SCORE_THRESHOLD,
                                               NMS_IOU_THRESHOLD)).reshape(-1)
            for i in keep.tolist():
                token = self.classes[class_ids[i]]
                characters.append({
                    "token": token,
                    "char": ARABIC_CHARS.get(token, token),
                    "is_arabic": token in ARABIC_CHARS,
                    "confidence": confidences[i],
                    "box": boxes[i],
                })
        characters.sort(key=lambda c: c["box"][0])
        text = "".join(" | {} | ".format(c["char"]) if c["is_arabic"] else c["char"]
                       for c in characters)
        return characters, text.strip(), len(boxes)
