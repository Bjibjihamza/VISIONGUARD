"""Export the OCR dataset for the CRNN reader.

    python training/dataset_export.py

train/valid: accepted rows of data/plates/plate_text_final.csv (original-resolution crops).
test:        standard plates of data/plates/test_text.csv, cropped from the annotated test boxes
             with the same margin as the train crops (scripts/prepare_crops.boxes_from_label).
Output: data/ocr_dataset/<split>/<name>.png + data/ocr_dataset/<split>.tsv (file \t target).
Targets are in physical left-to-right order without separators (serial, letter, region).
"""
import csv
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend" / "inference"))
from prepare_crops import boxes_from_label  # noqa: E402
from crnn_common import target_from_final  # noqa: E402

TWO_LINE = set((Path(__file__).resolve().parent / "two_line.txt").read_text(encoding="utf-8").split())

PLATES = ROOT / "data" / "plates"
OUT = ROOT / "data" / "ocr_dataset"


def write(split, items):
    (OUT / split).mkdir(parents=True, exist_ok=True)
    with (OUT / (split + ".tsv")).open("w", encoding="utf-8", newline="") as fh:
        for name, img, target in items:
            cv2.imwrite(str(OUT / split / name), img)
            fh.write("{}\t{}\t{}\n".format(name, target, 2 if name in TWO_LINE else 1))
    print("{}: {} samples".format(split, len(items)))


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    splits = {"train": [], "valid": []}
    skipped = 0
    with (PLATES / "plate_text_final.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["status"] != "accepted":
                continue
            target = target_from_final(row["final"])
            img = cv2.imread(str(PLATES / "crops" / row["crop"]))
            if target is None or img is None:
                skipped += 1
                continue
            splits[row["split"]].append((Path(row["crop"]).name, img, target))
    for split, items in splits.items():
        write(split, items)

    test = []
    with (PLATES / "test_text.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            target = target_from_final(row["text"])
            if target is None:   # ILLISIBLE / SPECIAL / unsupported letter
                continue
            img = cv2.imread(str(PLATES / "test" / "images" / row["image"]))
            label = PLATES / "test" / "labels" / (Path(row["image"]).stem + ".txt")
            boxes = boxes_from_label(label, img.shape[1], img.shape[0]) if label.is_file() else []
            if len(boxes) != 1:
                print("test: skipped {} ({} boxes)".format(row["image"], len(boxes)))
                skipped += 1
                continue
            l, t, r, b = boxes[0]
            test.append((Path(row["image"]).stem.split("_jpg")[0] + ".png", img[t:b, l:r], target))
    write("test", test)
    print("skipped:", skipped)


if __name__ == "__main__":
    main()
