# Third-party resources and licences

The source code of this repository is released under the [MIT License](LICENSE). It extends
[MLPDR](https://github.com/HamzaEzzRa/MLPDR) by Hamza Ezzaoui Rahali (MIT License, © 2021), whose
copyright notice is preserved in `LICENSE`.

## Models

| Resource | Origin | Licence / terms | How it is used |
|---|---|---|---|
| YOLOv3 plate detector (`yolov3-detection_final.weights`, `.cfg`) | MLPDR release [v1.0.0-beta](https://github.com/HamzaEzzRa/MLPDR/releases/tag/v1.0.0-beta); trained by its author on the UM6P MSDA dataset | MIT (MLPDR) | Downloaded from the upstream release by `scripts/download_models.py`; not stored in this repository |
| YOLOv3 character reader (`yolov3-ocr_final.weights`, `.cfg`) | Same release | MIT (MLPDR) | Optional baseline, same download path |
| CNN-CTC plate reader (`crnn_resnet18.onnx`, `charset.txt`) | Trained in this project (`training/train_crnn.py`) | Released with this repository for academic and research use; trained on the CC BY-SA 4.0 dataset below, backbone initialised with torchvision's ImageNet ResNet-18 weights | Published as a GitHub release asset, not in the Git history |

## Data

| Resource | Author | Licence | In this repository |
|---|---|---|---|
| [Moroccan License Plate Detection (YOLO format)](https://www.kaggle.com/datasets/ayoubalaoui0/moroccan-license-plate-detection-yolo-format), version 2 | Ayoub El Alaoui (Kaggle) | CC BY-SA 4.0 | Images are **not** redistributed; download them from Kaggle (`data/README.md`) |
| Plate transcriptions `data/plates/plate_text_final.csv`, `data/plates/test_text.csv` | VISIONGUARD team, derived from the dataset above | CC BY-SA 4.0 (same licence as the source dataset) | Included |
| Images in `docs/assets/` showing vehicles and plates | Adapted (cropped, annotated) from the Kaggle dataset above | CC BY-SA 4.0 | Included, with attribution in each caption |
| UM6P MSDA Moroccan plate dataset | Alahyane, El Fakir, Benjelloun, Chairi — [arXiv:2104.08244](https://arxiv.org/abs/2104.08244) | CC BY 4.0 (paper) | Cited as the reference dataset of the MLPDR models; not redistributed |
| Demonstration registry (`database/seed.py`) | VISIONGUARD team | MIT (code) | Plate numbers come from the public photographs; every vehicle and owner detail is fictitious |

## Software dependencies

| Component | Licence |
|---|---|
| OpenCV (`opencv-python`) | Apache 2.0 |
| NumPy | BSD-3-Clause |
| Pillow | MIT-CMU (HPND) |
| Flask, Werkzeug, Jinja2, Click, ItsDangerous | BSD-3-Clause |
| Requests | Apache 2.0 |
| PyTorch, torchvision | BSD-3-Clause |
| ONNX | Apache 2.0 |
| React, React DOM, Vite, @vitejs/plugin-react, oxlint | MIT |
| TypeScript | Apache 2.0 |
| Inter, Noto Sans Arabic (via Fontsource) | SIL Open Font License 1.1 |

Third-party names and logos belong to their respective owners and are used only to identify the
technologies involved.
