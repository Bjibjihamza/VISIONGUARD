# Models

Model files are kept out of the Git history. They live under `weights/` (ignored by Git) and are
described in [`scripts/models.json`](../scripts/models.json), which `scripts/download_models.py`
uses to download and verify them.

## Inventory

| File | Purpose | Location | Size (bytes) | Source | Licence | Required |
|---|---|---|---|---|---|---|
| `yolov3-detection_final.weights` | YOLOv3 licence-plate detector (Darknet) | `weights/detection/` | 246,305,388 | MLPDR release v1.0.0-beta | MIT | yes |
| `yolov3-detection.cfg` | Detector network definition | `weights/detection/` | 8,337 | MLPDR release v1.0.0-beta | MIT | yes |
| `crnn_resnet18.onnx` | CNN-CTC plate reader, ONNX opset 11, softmax included | `weights/crnn/` | 13,775,504 | VISIONGUARD release v1.0.0 | see below | yes |
| `charset.txt` | Reader character set `0123456789أبدهوط` (UTF-8) | `weights/crnn/` | 22 | VISIONGUARD release v1.0.0 | see below | yes |
| `yolov3-ocr_final.weights` | YOLOv3 character reader (baseline, `VG_OCR_ENGINE=yolov3`) | `weights/ocr/` | 246,650,028 | MLPDR release v1.0.0-beta | MIT | no |
| `yolov3-ocr.cfg` | Baseline network definition | `weights/ocr/` | 9,127 | MLPDR release v1.0.0-beta | MIT | no |

The class-name files of the YOLOv3 models (`classes-detection.names`, `classes-ocr.names`) are
part of the code in `backend/inference/`.

## SHA-256

```
a343e31068673acd38bcffda8f584a27324e6f92a85c1dd5d88c13c5ce32eff1  weights/detection/yolov3-detection_final.weights
64332d415a2f6db4ec97bafe8b1d52a683210e6463cdba05994f4cbeb2c66f5f  weights/detection/yolov3-detection.cfg
67e9236378db6688d990c0e36eb043ce864f5ffb914bbcb0bb795c47123f2651  weights/crnn/crnn_resnet18.onnx
b21ab79bf55a4d29df0172ea1e737bf28a72112feffdb5c9310cae1056fa6b98  weights/crnn/charset.txt
77f864a1ab2ba84b9165be4661c3b68b46cd1c956d8f82bfe2e7f282ff376641  weights/ocr/yolov3-ocr_final.weights
40f0bd6c037d4930f5c6ad43d1f25fbfd605fd56f368397375fa609c4eb3463d  weights/ocr/yolov3-ocr.cfg
```

## Download

```bash
python scripts/download_models.py           # required files
python scripts/download_models.py --all     # + optional YOLOv3 baseline reader
python scripts/download_models.py --check   # verify what is already in weights/
```

- **MLPDR files** are published by their author only inside the release archive
  [`MLPDR_1.0.0-beta.zip`](https://github.com/HamzaEzzRa/MLPDR/releases/tag/v1.0.0-beta) (683 MB,
  which also bundles a Windows executable build). The script reads the archive's central directory
  with HTTP range requests and transfers only the needed entries.
  *Manual alternative*: download the archive and copy `weights/detection/*` (and optionally
  `weights/ocr/*`) into this repository's `weights/` folder.
- **CNN-CTC files** are assets of this repository's
  [release v1.0.0](https://github.com/Bjibjihamza/VISIONGUARD/releases/tag/v1.0.0).
  *Manual alternative*: download `crnn_resnet18.onnx` and `charset.txt` into `weights/crnn/`.
- A local copy can be installed with `--from-dir <folder>` (same layout as `weights/`).

Each file is written to `*.part`, checked against its size and SHA-256, then moved into place;
a mismatching file is discarded.

## Licences

- MLPDR models: MIT, © 2021 Hamza Ezzaoui Rahali. According to the MLPDR README, they were trained
  on the UM6P MSDA dataset.
- CNN-CTC reader: produced by `training/train_crnn.py` and released with this repository for
  academic and research use. It was trained on transcriptions of the Kaggle *Moroccan License
  Plate Detection* dataset (CC BY-SA 4.0) and its backbone is initialised with torchvision's
  ImageNet ResNet-18 weights; reuse should keep these attributions.

## Reproducing the CNN-CTC reader

See [TRAINING.md](TRAINING.md). Training writes `crnn_resnet18.pt`, `crnn_resnet18.onnx`,
`charset.txt` and `train_log.csv` to `weights/crnn/`. A retrained model will not match the
published checksum exactly.
