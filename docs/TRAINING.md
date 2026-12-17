# Training the CNN-CTC plate reader

## 1. Dataset and annotation

Download the Kaggle images into `data/plates/` ([data/README.md](../data/README.md)). The
project's transcriptions are already in `data/plates/plate_text_final.csv` and
`data/plates/test_text.csv`.

| Step | Script | Output |
|---|---|---|
| Crop the 394 train/valid plate boxes with a small margin, contact sheets for review | `scripts/prepare_crops.py` | `data/plates/crops/`, labelling template `plate_text.csv` |
| Read every crop with the MLPDR YOLOv3 character reader (second opinion, never copied) | `scripts/check_labels.py` | `label_check.csv`, review sheets |
| Merge the passes with deterministic rules | `scripts/merge_labels.py` | `plate_text_final.csv` |
| Export the OCR dataset (train/valid from accepted labels, test from the annotated test boxes) | `training/dataset_export.py` | `data/ocr_dataset/{train,valid,test}` |

The transcription passes were:

- **Pass 1** — a multimodal generative model (Grok) transcribed every crop as
  `serial|letter|region`, marking illegible characters `?` and unreadable or special plates.
- **Pass 2** — the 256 crops that disagreed with the YOLOv3 reading or were doubtful were re-read on
  enlarged images by a second multimodal model (Claude). A team member compared both passes on a
  random sample of ten plates.
- **Merge** — a complete, standard pass-2 reading is accepted; an uncertain or unreadable one is
  excluded; without pass 2, a complete pass-1 reading (whose letter agrees with YOLOv3) is
  accepted; special plates are excluded. Nothing is guessed.

`plate_text_final.csv` keeps `pass1`, `pass2` and `model` next to the final decision, so every
label can be traced. Because the human check covers a sample, the rules favour exclusion over
correction. The intermediate files of `check_labels.py` and `merge_labels.py` are not shipped; the
final CSV is the reference.

| Split | Images | Plates (OCR) | أ | ب | د | و | ط | ه |
|---|---|---|---|---|---|---|---|---|
| Train | 294 | 223 | 96 | 61 | 32 | 16 | 10 | 8 |
| Validation | 84 | 59 | 25 | 15 | 7 | 7 | 3 | 2 |
| Test | 42 | 30 (OCR only) / 31 (full pipeline) | 11 | 7 | 5 | 4 | 3 | 0 |

The split follows the dataset author's partition by image. Some vehicles appear in several
consecutive photographs placed in different splits: 8 of the 30 test plates carry a number also
present in development (see [EVALUATION.md](EVALUATION.md)).

Examples of accepted training transcriptions (three one-line plates and one two-line plate):

<img src="assets/training-examples.jpg" alt="Four real training crops" width="700">

## 2. Environment

A separate environment is used for training (tested: Windows, Python 3.11.18, CUDA 12.4,
NVIDIA GeForce RTX 3050 Laptop GPU):

```bash
conda create -n visionguard-train python=3.11 -y
conda activate visionguard-train
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r training/requirements-train.txt
```

## 3. Train and export

```bash
# application environment (OpenCV 4.8)
python scripts/prepare_crops.py
python training/dataset_export.py
# training environment
python training/train_crnn.py
```

`train_crnn.py` trains the model, keeps the best epoch and exports it to ONNX (opset 11, softmax
included, static 1×3×64×256 input) so that OpenCV DNN can run it.

| Setting | Value |
|---|---|
| Input | crop stretched to 64×256, ImageNet normalisation; two-line plates converted to one line (bottom line, then top line) and over-sampled ×4 |
| Backbone | ResNet-18, ImageNet weights, `conv1`–`layer3`, strides (2, 1) in `layer2` and `layer3` |
| Head | Conv 4×1 + BN + ReLU; 2 × [Conv 1×3 + BN + ReLU + Dropout2d 0.2]; Conv 1×1 → 17 classes × 64 steps |
| Loss / decoding | CTC (blank = 0, `zero_infinity`) / greedy |
| Optimiser | AdamW, weight decay 1e-2; max LR 1e-3 (head), 3e-4 (backbone); OneCycle, 10 % warm-up |
| Batch, clipping, seed | 32, gradient norm 5, 42 |
| Epochs | up to 300; early stopping after 100 epochs without improvement |
| Selection | exact plates on validation, ties broken by validation loss |
| Augmentation | perspective ±7 %, rotation ±5° (p 0.5), brightness/contrast (p 0.8), gamma (p 0.3), greyscale (p 0.2), Gaussian noise (p 0.3), down/up-sampling (p 0.4), Gaussian (p 0.25) or motion (p 0.15) blur, JPEG quality 20–90 (p 0.5) |

The published model stopped at epoch 197 (about 2 s per epoch); epoch 97 was selected with
43/59 exact validation plates (72.9 %). Class imbalance is handled by augmentation and selection on
whole-plate accuracy, without class weighting; the rare letters ط and ه remain a known limitation.

<img src="assets/training-curves.png" alt="Training curves" width="760">

## 4. Evaluate

```bash
python training/evaluate.py      # application environment
```

See [EVALUATION.md](EVALUATION.md).
