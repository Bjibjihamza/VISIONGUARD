"""Compare the plate readers on the held-out test split (app env visionguard-anpr).

    python training/evaluate.py [--engines yolov3 crnn]

(a) OCR only: annotated test crops (data/ocr_dataset/test, from training/dataset_export.py).
    YOLOv3 gets the crop resized to 470x110 (as in the app), the CRNN the raw crop.
(b) Full pipeline: backend.anpr.ANPRService on every test image (YOLOv3 detector + reader +
    registry normalize_plate/lookup). A registry match is a found record equal to the ground truth;
    a false match is a found record that differs from the ground truth of the image.
Writes training/results/eval_<engine>.csv (per-plate predictions) and prints the summary.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend import registry  # noqa: E402
from backend.anpr import ANPRService  # noqa: E402
from backend.inference.detection import CROP_SIZE  # noqa: E402

DATA = ROOT / "data" / "ocr_dataset"
PLATES = ROOT / "data" / "plates"
RESULTS = Path(__file__).resolve().parent / "results"


def split_gt(target):
    return registry.normalize_plate(target)[1]


def score(pred_text, gt):
    """Per-field correctness of one reading (no guess: an unstructured reading gets no field)."""
    norm, seg = registry.normalize_plate(pred_text)
    seg = seg or {}
    return {
        "exact": norm is not None and seg == gt,
        "letter": seg.get("letter") == gt["letter"],
        "serial": seg.get("serial") == gt["serial"],
        "region": seg.get("region") == gt["region"],
    }


def level_a(engine, service, writer):
    rows = [l.split("\t") for l in (DATA / "test.tsv").read_text(encoding="utf-8").splitlines()]
    totals = {"exact": 0, "letter": 0, "serial": 0, "region": 0}
    times = []
    for name, target, _ in rows:
        img = cv2.imread(str(DATA / "test" / name))
        crop = cv2.resize(img, CROP_SIZE) if engine == "yolov3" else img
        service.reader.recognize(crop)  # warm-up excluded from timing on first image only
        t = time.perf_counter()
        _, text, _ = service.reader.recognize(crop)
        times.append((time.perf_counter() - t) * 1000)
        s = score(text, split_gt(target))
        for k in totals:
            totals[k] += s[k]
        writer.writerow({"level": "a", "item": name, "truth": target, "prediction": text,
                         "exact": int(s["exact"])})
    return dict(totals, n=len(rows), ms=sum(times) / len(times))


def level_b(engine, service, writer):
    truth = {}
    with (PLATES / "test_text.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            truth[row["image"]] = row["text"]
    out = {"images": 0, "standard": 0, "detected": 0, "exact": 0, "matches": 0, "false_matches": 0}
    times = []
    for path in sorted((PLATES / "test" / "images").glob("*.jpg")):
        img = cv2.imread(str(path))
        result = service.analyze(img)
        times.append(result["timings_ms"]["recognition"])
        gt_text = truth.get(path.name, "")
        gt_norm, _ = registry.normalize_plate(gt_text)
        out["images"] += 1
        out["standard"] += gt_norm is not None
        reads = [p["ocr"]["text"] for p in result["plates"]]
        norms = [p["recognition"]["normalized"] for p in result["plates"]]
        found = [p["lookup"]["record"]["vehicle"]["normalized_plate"] for p in result["plates"]
                 if p["lookup"]["status"] == "found"]
        if gt_norm is not None:
            out["detected"] += bool(result["plates"])
            out["exact"] += gt_norm in norms
            out["matches"] += gt_norm in found
        out["false_matches"] += sum(f != gt_norm for f in found)
        writer.writerow({"level": "b", "item": path.name, "truth": gt_text, "prediction": " / ".join(reads),
                         "exact": int(gt_norm is not None and gt_norm in norms)})
    out["ms"] = sum(times) / max(1, len(times))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["yolov3", "crnn"])
    engines = ap.parse_args().engines
    RESULTS.mkdir(exist_ok=True)
    summary = {}
    for engine in engines:
        service = ANPRService(ocr_engine=engine)
        with (RESULTS / "eval_{}.csv".format(engine)).open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=["level", "item", "truth", "prediction", "exact"])
            writer.writeheader()
            summary[engine] = (level_a(engine, service, writer), level_b(engine, service, writer))

    print("\n(a) OCR on annotated test crops")
    print("{:8} {:>7} {:>7} {:>7} {:>7} {:>9}".format("engine", "exact", "letter", "serial", "region", "ms/plate"))
    for e, (a, _) in summary.items():
        n = a["n"]
        print("{:8} {:>7} {:>7} {:>7} {:>7} {:>9.1f}".format(
            e, *["{}/{}".format(a[k], n) for k in ("exact", "letter", "serial", "region")], a["ms"]))
    print("\n(b) Full pipeline (YOLOv3 detector + reader + registry), all test images")
    print("{:8} {:>9} {:>7} {:>9} {:>13} {:>9}".format("engine", "detected", "exact", "matches", "false_match",
                                                     "ms/image"))
    for e, (_, b) in summary.items():
        s = b["standard"]
        print("{:8} {:>9} {:>7} {:>9} {:>13} {:>9.1f}".format(
            e, "{}/{}".format(b["detected"], s), "{}/{}".format(b["exact"], s), "{}/{}".format(b["matches"], s),
            b["false_matches"], b["ms"]))


if __name__ == "__main__":
    main()
