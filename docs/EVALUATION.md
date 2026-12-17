# Evaluation

## Protocols

The two readers — the MLPDR YOLOv3 character reader and the CNN-CTC reader — are compared with the
same detector, images and registry. The fixed test set (42 Kaggle test images) was never used for
training or model selection. Its labels were read manually: 31 standard plates, 8 unreadable,
3 special plates.

| Protocol | Input | What it measures |
|---|---|---|
| **(a) OCR only** | 30 test crops cut from the annotated boxes of the standard plates (one image with two boxes is left out) | reader quality alone |
| **(b) Full pipeline** | the 42 test images through the running service: detector → reader → format check → registry | end-to-end behaviour; accuracy on the 31 standard plates, false matches on all 42 images |

A reading is correct only if serial, letter and region are all exact. `training/evaluate.py`
produces both protocols; the per-plate files are in `training/results/`.

## Results

| | YOLOv3 reader | CNN-CTC reader |
|---|---|---|
| (a) exact plate | 8/30 (26.7 %) [14.2, 44.4] | **24/30 (80.0 %) [62.7, 90.5]** |
| (a) Arabic letter | 15/30 (50.0 %) | 27/30 (90.0 %) |
| (a) serial | 9/30 (30.0 %) | 25/30 (83.3 %) |
| (a) region | 15/30 (50.0 %) | 28/30 (93.3 %) |
| (b) standard plates detected | 30/31 | 30/31 |
| (b) exact plate | 11/31 (35.5 %) [21.1, 53.1] | **25/31 (80.6 %) [63.7, 90.8]** |
| (b) found in the registry | 11 | 21 |
| (b) false registry matches (42 images) | 0 | 0 |

Brackets: 95 % Wilson intervals. With 30–31 plates, one plate is worth more than 3 points.
Four exact CNN-CTC readings are *not found* simply because those plates are not in the 36-vehicle
demonstration registry.

## Unseen plates

The test set shares no image with the development data, but the public dataset sometimes contains
several photographs of the same vehicle. Eight of the 30 test plates carry a registration number
also present in development (7 in train, 1 in validation):

| Test subset | Plates | YOLOv3 | CNN-CTC |
|---|---|---|---|
| number already seen | 8 | 2/8 | 8/8 |
| number never seen | 22 | 6/22 (27.3 %) [13.2, 48.2] | **16/22 (72.7 %) [51.8, 86.8]** |
| all | 30 | 8/30 | 24/30 |

The never-seen subset is the more conservative estimate; the gain over the baseline holds on it.
This is an image-level split, not a vehicle-level one; a vehicle-level split is recommended for
future evaluations.

## Timing (CPU, OpenCV DNN, laptop)

| Measure | Date | YOLOv3 | CNN-CTC |
|---|---|---|---|
| Reader only, 30 crops, mean (ms) | 25 Nov 2026 | 312 | 29 |
| Reader only, 30 crops, mean / median (ms) | 16 Dec 2026 | 352.1 / 334.7 | 38.3 / 29.4 |
| Reading inside the pipeline, 42 images, mean (ms) | 25 Nov / 16 Dec 2026 | 255 / 328.3 | 26 / 31.6 |
| Full processing of one image, median (ms) | 16 Dec 2026 | 703.5 | 384.5 |
| Reader weights | — | 235.2 MiB | 13.1 MiB (−94.4 %) |

Full processing is now dominated by the YOLOv3 detector.

## Error analysis (CNN-CTC, full pipeline, 6/31)

| Truth | Reading | Error type |
|---|---|---|
| 76121 \| و \| 1 | 76121 \| أ \| 1 | letter confused with the majority letter |
| 74535 \| أ \| 26 | 4535 \| أ \| 26 | first digit missed |
| 16653 \| ب \| 1 | 6653ب | digit and region missed (invalid format) |
| 95871 \| ط \| 6 | 9587146 | rare letter ط not recognised (invalid format) |
| 60867 \| أ \| 34 | — | plate not detected |
| 6290 \| أ \| 44 | 86290 \| أ \| 44 | extra digit |

Two errors are stopped by the format check; the three format-valid errors are absent from the
registry, so none leads to a false identification. On 4 of the 8 unreadable plates and on one
special plate, the reader still produces a format-valid reading; none was in the registry. The
model score is displayed, but no rejection threshold is applied yet: calibrating one on the
validation set is the next step, and the reading remains a lead for human review.

<img src="assets/reader-errors.jpg" alt="Real reader errors" width="700">

## Earlier exploratory tests

Before training the new reader, the restored MLPDR pipeline detected a plate in 36 of the 42 test
images and its YOLOv3 reader read 11 of 30 legible plates exactly. General-purpose OCR engines
tried under the same conditions read 0/30 (RapidOCR) and at most 1/30 (PaddleOCR, Arabic
PP-OCRv5) plates exactly: they read the digits but not the isolated Arabic letter. These
exploratory runs guided the decision to train a specialised reader; the figures above are the
reference evaluation.

## Functional tests

With the service running and the Kaggle test images in place:

```bash
python scripts/e2e_check.py --base http://127.0.0.1:5000
```

51 checks: service health, the 42 test images (valid response: plates detected or none), and
malformed requests — blank PNG (*no plate*), missing file (400), corrupt JPEG (400), GIF (415),
PNG renamed `.jpg` (accepted, real format checked), 10×10 image (400), 16 MB upload (413).
