"""End-to-end API check against a running backend.

    python scripts/e2e_check.py [--base http://127.0.0.1:5000]
"""
import argparse
import io
import sys
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def png_bytes(size, color=(0, 0, 0)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:5000")
    base = parser.parse_args().base.rstrip("/")
    url = base + "/api/analyze"
    failures = 0

    def check(name, condition, detail=""):
        nonlocal failures
        failures += not condition
        print("{:4} {} {}".format("OK" if condition else "FAIL", name, detail))

    health = requests.get(base + "/api/health", timeout=10)
    check("health", health.ok and health.json().get("models_loaded"), health.text.strip())

    for path in sorted((ROOT / "data" / "plates" / "test" / "images").glob("*.jpg")):
        with path.open("rb") as fh:
            r = requests.post(url, files={"image": (path.name, fh, "image/jpeg")}, timeout=60)
        body = r.json()
        plates = body.get("plates", [])
        summary = "; ".join("{} [{}|{}]".format(p["ocr"]["text"], p["recognition"]["status"],
                                                p["lookup"]["status"]) for p in plates)
        check(path.name, r.status_code == 200 and body["status"] in ("plates_detected", "no_plate"),
              "{} ms  {}".format(body.get("processing_ms"), summary or "no plate"))

    cases = [
        ("blank PNG -> no_plate", {"image": ("blank.png", png_bytes((400, 300)), "image/png")}, 200),
        ("missing file -> 400", {}, 400),
        ("corrupt JPEG -> 400", {"image": ("bad.jpg", b"not an image", "image/jpeg")}, 400),
        ("GIF extension -> 415", {"image": ("x.gif", png_bytes((64, 64)), "image/gif")}, 415),
        ("PNG renamed .jpg is accepted", {"image": ("x.jpg", png_bytes((64, 64)), "image/jpeg")}, 200),
        ("tiny image -> 400", {"image": ("tiny.png", png_bytes((10, 10)), "image/png")}, 400),
        ("oversized upload -> 413", {"image": ("big.jpg", b"0" * (16 * 1024 * 1024), "image/jpeg")}, 413),
    ]
    for name, files, expected in cases:
        r = requests.post(url, files=files, timeout=60)
        extra = r.json().get("status") or r.json().get("error", {}).get("message", "")
        check(name, r.status_code == expected, "HTTP {} {}".format(r.status_code, extra))
    r = requests.post(url, files={"image": ("blank.png", png_bytes((400, 300)), "image/png")}, timeout=60)
    check("blank PNG status", r.json().get("status") == "no_plate", r.json().get("status"))

    print("\n{} failure(s)".format(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
