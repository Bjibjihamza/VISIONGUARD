# Data

Images are not versioned. Only the plate transcriptions produced by the project are included
(`data/plates/*.csv`, CC BY-SA 4.0, derived from the dataset below).

## 1. Download the plate dataset

Source: [Moroccan License Plate Detection (YOLO format)](https://www.kaggle.com/datasets/ayoubalaoui0/moroccan-license-plate-detection-yolo-format),
Ayoub El Alaoui, Kaggle, version 2, CC BY-SA 4.0 — 420 photographs with plate bounding boxes,
split by the author into 294 train / 84 valid / 42 test images.

Download it from the Kaggle page (a free Kaggle account is required), or with the Kaggle CLI:

```bash
kaggle datasets download -d ayoubalaoui0/moroccan-license-plate-detection-yolo-format -p data/plates --unzip
```

Expected layout (the two CSV files are already in the repository):

```
data/plates/
├── data.yaml                 nc: 1, names: ['plate']
├── train/images, labels      294 images
├── valid/images, labels       84 images
├── test/images, labels        42 images   fixed evaluation set, never used for training or model selection
├── plate_text_final.csv      transcriptions of the 394 train/valid plate crops (282 accepted)
└── test_text.csv             manual reading of the 42 test images (31 standard, 8 unreadable, 3 special)
```

## 2. Plate transcriptions

`plate_text_final.csv` — one row per plate crop produced by `scripts/prepare_crops.py`:

| Column | Content |
|---|---|
| `crop` | `<split>/<image-stem>_<k>.png` |
| `final` | accepted text `serial|letter|region`, e.g. `30109|ب|26` |
| `status` | `accepted` (282) or `excluded` (112: uncertain, unreadable or special) |
| `note` | rule that produced the decision (`pass2`, `pass1 + model letter`, ...) |
| `pass1`, `pass2`, `model` | AI-assisted first pass, careful second pass (256 crops), YOLOv3 reading |

`test_text.csv` — `image,text`; `ILLISIBLE` marks an unreadable plate and `SPECIAL:` a plate
outside the standard format. The test labels were read manually, independently of any model.

The annotation workflow is described in [docs/TRAINING.md](../docs/TRAINING.md#1-dataset-and-annotation).

## 3. Build the OCR dataset

```bash
python scripts/prepare_crops.py        # crops of the train/valid boxes (data/plates/crops/)
python training/dataset_export.py      # data/ocr_dataset/{train,valid,test}: 223 / 59 / 30 crops
```
