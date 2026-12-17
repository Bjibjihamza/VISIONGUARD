"""VisionGuard ANPR — local Flask API.

    python -m backend.app            (from the repository root)

Serves the API on http://127.0.0.1:5000/api and, when built, the web app from frontend/dist.
"""
import io
import logging
import os
import warnings
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from . import registry
from .anpr import ANPRService

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "frontend" / "dist"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG"}  # MPO: multi-picture JPEG written by many phones
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MIN_SIDE = 32
Image.MAX_IMAGE_PIXELS = 50_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)

log = logging.getLogger("visionguard")


class UploadError(Exception):
    def __init__(self, message, status=400, code="invalid_image"):
        super().__init__(message)
        self.message, self.status, self.code = message, status, code


def decode_upload(storage):
    """Validate an uploaded file and return a BGR array (EXIF orientation applied)."""
    name = (storage.filename or "").lower()
    if Path(name).suffix not in ALLOWED_EXTENSIONS:
        raise UploadError("Format non pris en charge. Formats acceptés : JPG, JPEG, PNG.",
                          415, "unsupported_format")
    data = storage.read()
    if not data:
        raise UploadError("Le fichier est vide.", 400, "empty_file")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()
        if fmt not in ALLOWED_FORMATS:
            raise UploadError("Le contenu du fichier n'est pas une image JPEG ou PNG.",
                              415, "unsupported_format")
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
    except UploadError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise UploadError("Image trop grande (nombre de pixels excessif).", 413, "image_too_large")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise UploadError("Le fichier est illisible ou corrompu.", 400, "invalid_image")
    if min(image.size) < MIN_SIDE:
        raise UploadError("Image trop petite (minimum {} px de côté).".format(MIN_SIDE),
                          400, "image_too_small")
    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


def create_app(service=None):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.json.ensure_ascii = False  # keep Arabic characters as-is in JSON
    app.json.sort_keys = False
    anpr = service or ANPRService()

    def error(message, status, code):
        return jsonify({"error": {"code": code, "message": message}}), status

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "models_loaded": True,
                        "registry_records": registry.record_count(anpr.db_path)})

    @app.get("/api/system")
    def system():
        return jsonify(anpr.system_info())

    @app.post("/api/analyze")
    def analyze():
        storage = request.files.get("image")
        if storage is None:
            return error("Aucune image fournie.", 400, "missing_image")
        try:
            img = decode_upload(storage)
        except UploadError as exc:
            return error(exc.message, exc.status, exc.code)
        return jsonify(anpr.analyze(img))

    @app.errorhandler(413)
    def too_large(_):
        return error("Fichier trop volumineux (maximum {} Mo).".format(MAX_UPLOAD_BYTES // 2 ** 20),
                     413, "file_too_large")

    @app.errorhandler(Exception)
    def unexpected(exc):
        if isinstance(exc, HTTPException):
            if request.path.startswith("/api/"):
                return error(exc.description, exc.code, "http_error")
            return exc
        log.exception("Analysis failed")
        return error("Erreur interne lors de l'analyse.", 500, "internal_error")

    @app.get("/", defaults={"path": ""})
    @app.get("/<path:path>")
    def frontend(path):
        if not DIST.is_dir() or path.startswith("api/"):
            return error("Ressource introuvable.", 404, "not_found")
        target = DIST / path
        if path and target.is_file():
            return send_from_directory(DIST, path)
        return send_from_directory(DIST, "index.html")

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log.info("Loading YOLOv3 models...")
    application = create_app()
    log.info("Models loaded. Listening on http://127.0.0.1:5000")
    application.run(host="127.0.0.1", port=int(os.environ.get("VG_PORT", 5000)),
                    debug=False, threaded=True)
