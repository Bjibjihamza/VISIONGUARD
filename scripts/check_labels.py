"""Cross-check plate text labels against the YOLOv3 character reader.

    python scripts/check_labels.py

Reads data/plates/plate_text.csv, writes data/plates/label_check.csv and review sheets in
data/plates/crops/review/ for every label that disagrees with the model or is malformed.
The model is only a second opinion: disagreements are reviewed by a human, never auto-corrected.
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.anpr import OCR_MODEL  # noqa: E402
from backend.inference.detection import CROP_SIZE  # noqa: E402
from backend.inference.ocr import PlateReader  # noqa: E402

PLATES = ROOT / "data" / "plates"
STANDARD = re.compile(r"^([0-9?]{1,5})\|([أبدهوط?])\|([0-9?]{1,2})$")


def segments(text):
    m = STANDARD.match(text)
    return m.groups() if m else None


def model_segments(text):
    """Split a YOLOv3 reading 'digits | letter | digits' (letter optional) into parts."""
    parts = [p.strip() for p in text.split("|")]
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    return re.sub(r"\D", "", text), "", ""


def main():
    rows = list(csv.DictReader((PLATES / "plate_text.csv").open(encoding="utf-8-sig")))
    reader = PlateReader()
    reader.load_model(*OCR_MODEL)

    kinds, letters, results = Counter(), Counter(), []
    for row in rows:
        label = row["text"].strip()
        seg = segments(label)
        if label == "ILLISIBLE":
            kind = "illisible"
        elif label.startswith("SPECIAL:"):
            kind = "special"
        elif seg is None:
            kind = "malformed"
        else:
            kind = "partial" if "?" in label else "standard"
        kinds[kind] += 1
        check = {"id": row["id"], "crop": row["crop"], "label": label, "kind": kind,
                 "model": "", "serial": "", "letter": "", "region": "", "review": ""}
        if kind in ("standard", "partial"):
            letters[seg[1]] += 1
            img = cv2.imread(str(PLATES / "crops" / row["crop"]))
            _, text, _ = reader.recognize(cv2.resize(img, CROP_SIZE))
            ms, ml, mr = model_segments(text)
            check["model"] = text
            check["serial"] = "ok" if ms == seg[0] else "diff"
            check["letter"] = "ok" if ml == seg[1] else ("missing" if not ml else "diff")
            check["region"] = "ok" if mr == seg[2] else "diff"
            # Review when the model reads a different letter, or nothing matches at all.
            if check["letter"] == "diff" or "ok" not in (check["serial"], check["letter"], check["region"]):
                check["review"] = "yes"
        elif kind == "malformed":
            check["review"] = "yes"
        results.append(check)

    with (PLATES / "label_check.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    review = [r for r in results if r["review"]]
    out = PLATES / "crops" / "review"
    out.mkdir(exist_ok=True)
    for f in out.glob("*.jpg"):
        f.unlink()
    tiles = []
    for r in review:
        img = cv2.imread(str(PLATES / "crops" / r["crop"]))
        img = cv2.resize(img, (int(img.shape[1] * 80 / img.shape[0]), 80), interpolation=cv2.INTER_CUBIC)
        img = img[:, :360] if img.shape[1] > 360 else cv2.copyMakeBorder(
            img, 0, 0, 0, 360 - img.shape[1], cv2.BORDER_CONSTANT, value=(235, 235, 235))
        tiles.append(cv2.copyMakeBorder(img, 22, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        cv2.putText(tiles[-1], "id {}".format(r["id"]), (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for s in range(0, len(tiles), 12):
        chunk = tiles[s:s + 12] + [np.full_like(tiles[0], 255)] * (12 - len(tiles[s:s + 12]))
        sheet = np.vstack([np.hstack(chunk[i:i + 3]) for i in range(0, 12, 3)])
        cv2.imwrite(str(out / "review_{:02d}.jpg".format(s // 12 + 1)), sheet)

    checked = [r for r in results if r["model"] or r["kind"] in ("standard", "partial")]
    agree = Counter((r["serial"], r["letter"], r["region"]) == ("ok", "ok", "ok") for r in checked)
    letter_cmp = Counter(r["letter"] for r in checked)
    print("kinds:", dict(kinds))
    print("letters in labels:", dict(letters))
    print("model agrees fully on {}/{} labelled plates".format(agree[True], len(checked)))
    print("letter: ok {ok}, model reads another letter {diff}, model sees no letter {missing}".format(
        ok=letter_cmp["ok"], diff=letter_cmp["diff"], missing=letter_cmp["missing"]))
    print("to review:", len(review), "->", out)


if __name__ == "__main__":
    main()
