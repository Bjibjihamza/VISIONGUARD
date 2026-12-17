"""CRNN-CTC plate reader (ResNet-18 backbone, convolutional sequence head), ONNX in OpenCV DNN.

Trained by training/train_crnn.py. Same contract as PlateReader.recognize.
"""
from pathlib import Path

import cv2
import numpy as np

from . import crnn_common as cc

ARABIC_TOKENS = {"أ": "a", "ب": "b", "د": "d", "ه": "h", "و": "waw", "ط": "t"}


class CrnnPlateReader:
    def load_model(self, onnx_path, charset_path):
        self.onnx_path = Path(onnx_path)
        charset = Path(charset_path).read_text(encoding="utf-8").strip()
        if charset != cc.CHARSET:
            raise ValueError("charset.txt does not match crnn_common.CHARSET")
        self.net = cv2.dnn.readNetFromONNX(str(self.onnx_path))
        self.classes = list(cc.CHARSET)

    def _run(self, batch):
        outs = []
        for x in batch:  # one image per forward pass (OpenCV DNN, static input)
            self.net.setInput(x[None])
            p = self.net.forward()            # (1, C, 1, T) softmax probabilities
            outs.append(p[0, :, 0, :].T)       # (T, C)
        return np.stack(outs)

    def recognize(self, plate_img):
        """Return (characters, text, candidates).

        characters: decoded CTC characters, left to right in the reading order; confidence is the
        model's softmax probability of that character (max over its frames); box is the frame span
        mapped back onto the (one-line) image given to the network, in crop pixels.
        text: 'serial | letter | region' when the reading has the plate structure, else the raw string.
        candidates: number of layout variants read (1, or 2 for a narrow crop read as two-line too).
        """
        reading = cc.read_crop(self._run, plate_img)
        h, w = plate_img.shape[:2]
        line_w = w * 2 if reading["layout"] == 2 else w
        line_h = h // 2 if reading["layout"] == 2 else h
        step = line_w / float(reading["frames"])
        characters = []
        for char, prob, t0, t1 in reading["chars"]:
            x0, x1 = int(t0 * step), int(min(line_w, (t1 + 1) * step))
            box = [x0, 0, max(1, x1 - x0), line_h]
            if reading["layout"] == 2:  # map back to the two-line crop: bottom half then top half
                box = [x0, line_h, box[2], line_h] if x0 < w else [x0 - w, 0, box[2], line_h]
            characters.append({
                "token": ARABIC_TOKENS.get(char, char),
                "char": char,
                "is_arabic": char in ARABIC_TOKENS,
                "confidence": prob,
                "box": box,
            })
        parts = cc.plate_parts(reading["text"])
        text = " | ".join(parts) if parts else reading["text"]
        return characters, text, len(reading["variants"])

    def describe(self):
        layers = self.net.getLayerNames()
        return {
            "architecture": "CRNN-CTC (ResNet-18 + tête convolutionnelle)",
            "framework": "PyTorch → ONNX (OpenCV DNN)",
            "weights_file": self.onnx_path.name,
            "weights_mb": round(self.onnx_path.stat().st_size / 2 ** 20, 1),
            "layers": len(layers),
            "inference_input": "{}×{}".format(cc.INPUT_W, cc.INPUT_H),
            "classes": self.classes,
            "decoding": "CTC glouton (blank + {} caractères)".format(len(cc.CHARSET)),
            "two_line_handling": "Recadrage étroit (l/h < {}) lu aussi en deux lignes; "
                                 "le score du modèle choisit".format(cc.TWO_LINE_MAX_ASPECT),
        }
