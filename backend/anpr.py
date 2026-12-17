"""ANPR service: plate detection -> character recognition -> registry lookup."""
import base64
import logging
import os
import platform
import re
import threading
import time
from collections import Counter
from pathlib import Path

import cv2

from . import registry
from .inference import detection as det_module
from .inference import ocr as ocr_module
from .inference.detection import PlateDetector
from .inference.ocr import PlateReader
from .inference.crnn_ocr import CrnnPlateReader

log = logging.getLogger("visionguard")

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights"
DETECTION_MODEL = (WEIGHTS / "detection" / "yolov3-detection_final.weights",
                   WEIGHTS / "detection" / "yolov3-detection.cfg")
OCR_MODEL = (WEIGHTS / "ocr" / "yolov3-ocr_final.weights",
             WEIGHTS / "ocr" / "yolov3-ocr.cfg")
# Character recognition engines. New engines (e.g. a fine-tuned model) are added here.
CRNN_MODEL = (WEIGHTS / "crnn" / "crnn_resnet18.onnx", WEIGHTS / "crnn" / "charset.txt")
OCR_ENGINES = ("yolov3", "crnn")
DEFAULT_OCR_ENGINE = os.environ.get("VG_OCR_ENGINE", "crnn").strip().lower()


def _jpeg_data_url(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _ms(start):
    return round((time.perf_counter() - start) * 1000, 1)


def _describe_network(weights, cfg, net, classes, module):
    """Facts read from the cfg/weights files and the loaded network (nothing hard-coded)."""
    text = cfg.read_text(encoding="utf-8")
    sections = Counter(re.findall(r"^\[(\w+)\]", text, flags=re.M))
    declared = dict(re.findall(r"^(width|height)\s*=\s*(\d+)", text, flags=re.M))
    return {
        "architecture": "YOLOv3",
        "framework": "Darknet (.cfg / .weights)",
        "weights_file": weights.name,
        "weights_mb": round(weights.stat().st_size / 2 ** 20, 1),
        "layers": len(net.getLayerNames()),
        "convolutional_layers": sections.get("convolutional", 0),
        "residual_blocks": sections.get("shortcut", 0),
        "detection_scales": sections.get("yolo", 0),
        "output_layers": list(net.getUnconnectedOutLayersNames()),
        "trained_input": "{}×{}".format(declared.get("width"), declared.get("height")),
        "inference_input": "{}×{}".format(*module.INPUT_SIZE),
        "classes": classes,
        "score_threshold": module.SCORE_THRESHOLD,
        "nms_score_threshold": module.NMS_SCORE_THRESHOLD,
        "nms_iou_threshold": module.NMS_IOU_THRESHOLD,
    }


class ANPRService:
    """Loads both YOLOv3 networks once; inference is serialized (cv2.dnn nets are not thread-safe)."""

    def __init__(self, db_path=registry.DB_PATH, ocr_engine=None):
        ocr_engine = (ocr_engine or DEFAULT_OCR_ENGINE)
        if ocr_engine not in OCR_ENGINES:
            raise ValueError("Unknown OCR engine '{}' (expected one of {})".format(ocr_engine, OCR_ENGINES))
        for path in DETECTION_MODEL:
            if not path.is_file():
                raise FileNotFoundError("Missing model file: {}".format(path))
        self.db_path = Path(db_path)
        if not self.db_path.is_file():
            raise FileNotFoundError("Missing registry: {} (run database/seed.py)".format(self.db_path))
        start = time.perf_counter()
        self.detector = PlateDetector()
        self.detector.load_model(*DETECTION_MODEL)
        self.ocr_fallback = None
        model = CRNN_MODEL if ocr_engine == "crnn" else OCR_MODEL
        for path in model:
            if not path.is_file():
                raise FileNotFoundError("Missing model file: {}".format(path))
        self.reader = CrnnPlateReader() if ocr_engine == "crnn" else PlateReader()
        self.reader.load_model(*model)
        self.ocr_engine = ocr_engine
        log.info("OCR engine: %s", self.ocr_engine)
        self.load_ms = _ms(start)
        self._lock = threading.Lock()

    def system_info(self):
        detection = _describe_network(*DETECTION_MODEL, self.detector.net, self.detector.classes, det_module)
        detection["task"] = "Localisation des plaques"
        detection["crop_size"] = "{}×{}".format(*det_module.CROP_SIZE)
        if self.ocr_engine == "crnn":
            recognition = self.reader.describe()
            recognition["task"] = "Lecture de séquence (CTC) sur le recadrage de la plaque"
            order = "Ordre de lecture du décodage CTC (série, lettre, région)"
        else:
            recognition = _describe_network(*OCR_MODEL, self.reader.net, self.reader.classes, ocr_module)
            recognition["task"] = "Détection et classification des caractères"
            recognition["arabic_tokens"] = ocr_module.ARABIC_CHARS
            order = "Tri gauche → droite (abscisse des boîtes)"
        return {
            "runtime": {
                "ocr_engine": self.ocr_engine,
                "ocr_fallback": self.ocr_fallback,
                "engine": "OpenCV DNN {}".format(cv2.__version__),
                "device": "CPU",
                "python": platform.python_version(),
                "models_load_ms": self.load_ms,
            },
            "detection_model": detection,
            "recognition_model": recognition,
            "postprocessing": {
                "character_order": order,
                "plate_format": registry.PLATE_PATTERN.pattern,
            },
            "registry": {
                "engine": "SQLite {}".format(__import__("sqlite3").sqlite_version),
                "matching": "Correspondance exacte, requête paramétrée",
                "records": registry.record_count(self.db_path),
            },
        }

    def analyze(self, img):
        """Analyze a BGR image. Every value returned comes from the models or the registry."""
        started = time.perf_counter()
        height, width = img.shape[:2]
        with self._lock:
            t = time.perf_counter()
            detections, det_stats = self.detector.find_plates(img)
            detection_ms = _ms(t)
            readings, ocr_ms = [], []
            ocr_inputs = [d["crop"] if self.ocr_engine == "yolov3" else d["raw_crop"] for d in detections]
            for crop in ocr_inputs:
                t = time.perf_counter()
                readings.append(self.reader.recognize(crop))
                ocr_ms.append(_ms(t))

        t_lookup = time.perf_counter()
        plates = []
        for index, (det, crop, (characters, text, candidates)) in enumerate(
                zip(detections, ocr_inputs, readings), start=1):
            normalized, segments = registry.normalize_plate(text)
            if normalized is None:
                lookup = {"status": "not_performed", "record": None}
            else:
                record = registry.lookup(normalized, self.db_path)
                lookup = {"status": "found" if record else "not_found", "record": record}
            scores = [c["confidence"] for c in characters]
            x, y, w, h = det["box"]
            plates.append({
                "index": index,
                "box": {"x": x, "y": y, "width": w, "height": h},
                "detection_confidence": round(det["confidence"], 4),
                "crop": _jpeg_data_url(crop),  # the exact image given to the OCR engine
                "crop_size": {"width": crop.shape[1], "height": crop.shape[0]},
                "ocr": {
                    "text": text,
                    "characters": [{
                        "char": c["char"], "token": c["token"], "is_arabic": c["is_arabic"],
                        "confidence": round(c["confidence"], 4),
                        "box": dict(zip(("x", "y", "width", "height"), c["box"])),
                    } for c in characters],
                    "min_confidence": round(min(scores), 4) if scores else None,
                    "mean_confidence": round(sum(scores) / len(scores), 4) if scores else None,
                    "candidates": candidates,
                    "inference_ms": ocr_ms[index - 1],
                    "engine": self.ocr_engine,
                },
                "recognition": {
                    "status": "valid" if normalized else ("empty" if not characters else "invalid"),
                    "normalized": normalized,
                    "segments": segments,
                },
                "lookup": lookup,
            })
        lookup_ms = _ms(t_lookup)

        return {
            "status": "plates_detected" if plates else "no_plate",
            "processing_ms": round((time.perf_counter() - started) * 1000),
            "timings_ms": {
                "detection": detection_ms,
                "recognition": round(sum(ocr_ms), 1),
                "lookup": lookup_ms,
            },
            "detection": det_stats,
            "image": {"width": width, "height": height},
            "plates": plates,
        }
