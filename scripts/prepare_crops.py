"""Crop every annotated plate of the train/valid splits for text labelling.

    python scripts/prepare_crops.py

Reads data/plates/{train,valid}/labels (YOLO boxes or polygons, normalized), writes:
  data/plates/crops/<split>/<image-stem>_<k>.png   plate crop, original resolution, small margin
  data/plates/crops/sheets/sheet_NNN.jpg           numbered contact sheets for visual review
  data/plates/plate_text.csv                       labelling template (text column empty)
The test split is never cropped here: it stays the evaluation set.
"""
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PLATES = ROOT / "data" / "plates"
OUT = PLATES / "crops"
MARGIN = 0.06          # margin around the annotation, relative to the plate size
MIN_SIDE = 8           # ignore degenerate annotations (pixels)
SHEET_COLS, SHEET_ROWS, TILE_H, TILE_W = 3, 8, 70, 300


def boxes_from_label(path, width, height):
    """Axis-aligned pixel boxes from YOLO box or polygon lines (same crop style as the detector)."""
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) < 5:
            continue
        coords = [float(v) for v in values[1:]]
        if len(coords) == 4:
            cx, cy, w, h = coords
            x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:
            xs, ys = coords[0::2], coords[1::2]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        mx, my = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
        left, top = max(0, int((x0 - mx) * width)), max(0, int((y0 - my) * height))
        right, bottom = min(width, int(round((x1 + mx) * width))), min(height, int(round((y1 + my) * height)))
        if right - left >= MIN_SIDE and bottom - top >= MIN_SIDE:
            boxes.append((left, top, right, bottom))
    return sorted(boxes)


def tile(crop, name):
    scale = TILE_H / crop.shape[0]
    img = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), TILE_H), interpolation=cv2.INTER_CUBIC)
    img = img[:, :TILE_W] if img.shape[1] > TILE_W else cv2.copyMakeBorder(
        img, 0, 0, 0, TILE_W - img.shape[1], cv2.BORDER_CONSTANT, value=(235, 235, 235))
    img = cv2.copyMakeBorder(img, 20, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(img, name, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main():
    rows, tiles = [], []
    for split in ("train", "valid"):
        (OUT / split).mkdir(parents=True, exist_ok=True)
        for image_path in sorted((PLATES / split / "images").glob("*.jpg")):
            label_path = PLATES / split / "labels" / (image_path.stem + ".txt")
            img = cv2.imread(str(image_path))
            if img is None or not label_path.is_file():
                continue
            height, width = img.shape[:2]
            stem = image_path.stem.split("_jpg")[0]
            for k, (l, t, r, b) in enumerate(boxes_from_label(label_path, width, height)):
                crop = img[t:b, l:r]
                name = "{}_{}".format(stem, k)
                cv2.imwrite(str(OUT / split / (name + ".png")), crop)
                rows.append({"crop": "{}/{}.png".format(split, name), "split": split,
                             "source_image": image_path.name, "width": crop.shape[1],
                             "height": crop.shape[0], "text": ""})
                tiles.append(tile(crop, "{:03d}  {}".format(len(rows), name)))

    sheets = OUT / "sheets"
    sheets.mkdir(exist_ok=True)
    per_sheet = SHEET_COLS * SHEET_ROWS
    blank = np.full_like(tiles[0], 255)
    for s in range(0, len(tiles), per_sheet):
        chunk = tiles[s:s + per_sheet] + [blank] * (per_sheet - len(tiles[s:s + per_sheet]))
        grid = [np.hstack(chunk[r * SHEET_COLS:(r + 1) * SHEET_COLS]) for r in range(SHEET_ROWS)]
        cv2.imwrite(str(sheets / "sheet_{:03d}.jpg".format(s // per_sheet + 1)), np.vstack(grid))

    csv_path = PLATES / "plate_text.csv"
    if csv_path.exists():
        print("Kept existing", csv_path, "(not overwritten)")
    else:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=["id", "crop", "split", "source_image", "width", "height", "text"])
            writer.writeheader()
            for i, row in enumerate(rows, start=1):
                writer.writerow(dict(id=i, **row))
    small = sum(1 for r in rows if r["height"] < 24)
    print("{} crops ({} train, {} valid), {} sheets, {} crops under 24 px high".format(
        len(rows), sum(r["split"] == "train" for r in rows), sum(r["split"] == "valid" for r in rows),
        len(list(sheets.glob("*.jpg"))), small))


if __name__ == "__main__":
    main()
