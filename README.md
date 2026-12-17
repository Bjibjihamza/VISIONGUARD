<div align="center">

# VISIONGUARD

**Mobile computer vision for road-safety observation — with a working Moroccan licence-plate recognition (ANPR) application**

ENSA Tétouan · *Vision par ordinateur* · Big Data & Artificial Intelligence · 2026/2027

![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178C6?logo=typescript&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV_DNN-4.8-5C3EE8?logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-opset_11-005CED?logo=onnx&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-registry-003B57?logo=sqlite&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

<img src="docs/assets/app-analysis-found.jpg" alt="VISIONGUARD ANPR application: a plate is detected, read character by character and found in the demonstration registry" width="900">

<sub>The web application after analysing a photograph: plate detected (97.2 %), read as <b>36170 | د | 26</b>, found in the demonstration registry. Vehicle and owner details are fictitious. Photo: <i>Moroccan License Plate Detection</i>, A. El Alaoui, Kaggle, CC BY-SA 4.0. The interface is in French.</sub>

</div>

---

## Contents

- [Overview](#overview)
- [Application preview](#application-preview)
- [Key features](#key-features)
- [System architecture](#system-architecture)
- [ANPR pipeline](#anpr-pipeline)
- [Dataset and annotation](#dataset-and-annotation)
- [Specialised OCR model](#specialised-ocr-model)
- [Experimental results](#experimental-results)
- [Getting started](#getting-started)
- [Model weights and datasets](#model-weights-and-datasets)
- [Repository structure](#repository-structure)
- [Academic documentation](#academic-documentation)
- [Team and acknowledgements](#team-and-acknowledgements)
- [Licence](#licence)

## Overview

**VISIONGUARD** is an academic project of the *Vision par ordinateur* (computer vision) module at
the École Nationale des Sciences Appliquées de Tétouan (Université Abdelmalek Essaâdi). It studies
how authorised vehicles equipped with a camera, a GNSS receiver and an embedded computing unit can
document *presumed* road violations — continuous-line crossing, red-light running, wrong-way
driving, prohibited parking — and turn them into verifiable observation files for a human
reviewer.

**Problem.** Fixed cameras cover only selected locations, while dangerous behaviour happens
everywhere in the city. A mobile, collaborative layer of observation can complement them, provided
it stays sober (only useful evidence leaves the vehicle), transparent (every alert explains its
reason and confidence) and under human control (the AI proposes, an authorised agent decides).

**Approach.** The project works at two levels:

1. **A complete smart-mobility architecture** — seven modules from synchronised acquisition to an
   analytics dashboard, a confidence index with an explicit *uncertain* class, a pilot scenario on a
   1.2 km urban route in Tétouan and a validation protocol with positive and negative scenarios.
2. **A functional ANPR application**, the first experimental building block: Moroccan plates are
   detected, read — including the Arabic letter — checked against the official format and looked up
   in a demonstration registry.

**Main contributions**

- A dataset of **282 transcribed Moroccan plates**, built from public images with an
  AI-assisted annotation procedure that excludes doubtful cases instead of correcting them.
- A specialised **CNN-CTC plate reader** (ResNet-18 transfer learning, fully convolutional head, no
  recurrent layer) that **triples exact readings** over the original YOLOv3 character reader, runs
  about **10× faster** on CPU and is **94 % lighter**.
- An end-to-end **web application** (React/TypeScript, Flask, OpenCV DNN, SQLite) that only
  identifies a vehicle from a reading that matches the plate format.

## Application preview

| Successful reading | Format check rejects an unreliable reading |
|---|---|
| <img src="docs/assets/app-analysis-found-2.jpg" alt="Second successful analysis: plate 43272 | د | 26 found in the registry" width="440"> | <img src="docs/assets/app-invalid-format.jpg" alt="Special plate detected; the reading does not follow the Moroccan format and the registry is not queried" width="440"> |
| Plate **43272 \| د \| 26** detected, read and found in the registry. | A special plate is detected (97 %), but the reading does not follow the standard Moroccan format: it is marked *invalid* and the registry is **not** queried. |

Each analysis shows the detected plate and its score, the crop passed to the reader, the
structured reading (serial · Arabic letter · region), every character with its model probability,
the format status, the registry result and the time spent in each stage. A *Technical details* tab
describes the loaded models from their own files.

<sub>Photos: <i>Moroccan License Plate Detection</i>, A. El Alaoui, Kaggle, CC BY-SA 4.0. Registry identities are fictitious.</sub>

## Key features

- **Plate detection** with the pretrained YOLOv3 model of [MLPDR](https://github.com/HamzaEzzRa/MLPDR) (OpenCV DNN, 320×320 input).
- **Plate reading** with a CNN-CTC sequence model that reads digits and the Arabic letter in one pass (`أ ب د ه و ط`), including two-line plates.
- **Structured output**: serial (1–5 digits) · letter · region (1–2 digits), raw and normalised forms, per-character probabilities.
- **Strict format validation**: nothing is guessed or corrected; a non-conforming reading is never sent to the registry.
- **Exact registry lookup** in a read-only SQLite database through a parameterised query; no endpoint lists the registry.
- **Input hardening**: JPEG/PNG only, real format checked, ≤ 15 MB, ≤ 50 Mpx, EXIF orientation, explicit 400/413/415 errors.
- **Transparency**: raw model scores, per-stage timings and model metadata read from the model files.
- **Baseline switch**: the original YOLOv3 character reader remains selectable for comparison.
- **Reproducible research code**: crop preparation, label merging, dataset export, training, ONNX export, evaluation and an end-to-end API check.

## System architecture

The overall VISIONGUARD architecture (design) and the part implemented in this repository:

```mermaid
flowchart LR
    subgraph V["On board the authorised vehicle (design)"]
        A["M1 · Synchronised acquisition<br/>camera + GNSS"] --> B["M2 · AI perception<br/>detection, tracking, plates"]
        B --> C["M3 · Map context<br/>road rules"]
        C --> D["M4 · Qualification<br/>confidence index, uncertain class"]
        D --> E["M5 · Observation file<br/>signed, minimal"]
    end
    subgraph S["Supervision platform (design)"]
        F["M6 · Human validation<br/>authorised agent"] --> G["M7 · Dashboard<br/>anonymous statistics"]
    end
    E -- "secure transmission" --> F
    B -. "implemented and evaluated" .-> P["<b>ANPR application</b><br/>this repository"]
    style P fill:#1769aa,color:#fff,stroke:#1769aa
```

The ANPR application:

```mermaid
flowchart LR
    UI["React + TypeScript<br/>web interface"] -- "POST /api/analyze" --> API["Flask API<br/>input validation"]
    API --> DET["YOLOv3 plate detector<br/>OpenCV DNN"]
    DET --> OCR["CNN-CTC reader<br/>ONNX · OpenCV DNN"]
    OCR --> FMT["Format validation<br/>no correction"]
    FMT -- "valid only" --> DB[("SQLite registry<br/>read-only, fictitious identities")]
    API -- "JSON: boxes, crops, characters,<br/>scores, status, timings" --> UI
```

A single Flask process serves the API and the built interface on `127.0.0.1:5000`. Both neural
networks run on CPU through OpenCV DNN; they are loaded once at start-up and inference is
serialised.

## ANPR pipeline

<p align="center"><img src="docs/assets/anpr-pipeline.png" alt="Vehicle image, YOLOv3 detection, plate crop, CNN-CTC reading 43272 | د | 26, format check and registry lookup" width="900"></p>

**Vehicle image → YOLOv3 detection → plate crop → CNN-CTC recognition → format validation → SQLite registry lookup.**
Every analysed plate ends in one explicit state: *found*, *not found* (valid reading absent from
the registry) or *not performed* (invalid reading). An image without a detected plate has its own
status.

## Dataset and annotation

**References.** The MLPDR models were trained on the **UM6P MSDA** Moroccan plate dataset
([Alahyane et al., 2021](https://arxiv.org/abs/2104.08244): 705 unique images, 17 characters). That
dataset was not accessible for this project, so a new reader needed another source of Moroccan
plates with their text.

**Selected dataset.** [*Moroccan License Plate Detection (YOLO format)*](https://www.kaggle.com/datasets/ayoubalaoui0/moroccan-license-plate-detection-yolo-format)
by Ayoub El Alaoui (CC BY-SA 4.0): 420 photographs, split by the author into 294 train / 84 valid /
42 test images. It contains plate boxes but no plate text, so the transcriptions were built here.

<p align="center"><img src="docs/assets/dataset-workflow.png" alt="Dataset workflow: 420 photos, 378 development photos, 394 crops, Grok first pass, YOLOv3 second opinion, Claude second pass on 256 crops, human sample check, deterministic merge: 282 accepted (223 train, 59 validation), 112 excluded; separate test branch: 42 photos, 31 standard plates, 30 test crops" width="900"></p>

1. **Crops** — the 378 development photos give 394 plate crops; the 42 test photos are set aside from the start.
2. **First pass** — a multimodal generative model (Grok) proposes a transcription; illegible characters are marked `?`.
3. **Second opinion** — the MLPDR YOLOv3 character reader reads every crop. It is never copied, only used to flag disagreements.
4. **Second pass** — the 256 doubtful or disagreeing crops are re-read on enlarged images by a second multimodal model (Claude). A team member checked this pass on a random sample of ten plates.
5. **Deterministic merge** — a complete, well-formed second-pass reading is accepted; an uncertain one is excluded. Without a second pass, a complete first-pass reading whose letter agrees with YOLOv3 is accepted. Special plates are excluded.

Result: **282 accepted** transcriptions (223 train / 59 validation) and 112 excluded. The **test
labels** (42 photos: 31 standard plates, 8 unreadable, 3 special) were read manually, independently
of any model; 30 test crops are used for the OCR-only test.

| Accepted transcription | Excluded crop |
|---|---|
| <img src="docs/assets/annotation-accepted.jpg" alt="Plate 10381 | د | 26" height="90"> | <img src="docs/assets/annotation-excluded.jpg" alt="Blurred plate judged unreadable" height="90"> |
| **10381 \| د \| 26** — pass 1 proposed و; pass 2 and YOLOv3 agree on د. | Pass 1 proposed a reading; pass 2 judged the plate unreadable, so it was excluded. |

Letters are strongly imbalanced (أ 121, ب 76, د 39, و 23, ط 13, ه 10 among the accepted plates);
ش does not occur and is not supported. Details: [docs/TRAINING.md](docs/TRAINING.md).

## Specialised OCR model

<p align="center"><img src="docs/assets/cnn-ctc-architecture.png" alt="CNN-CTC architecture: 64x256 input, ResNet-18 up to layer3 with (2,1) strides, 4x1 convolution, two 1x3 convolutions, 1x1 classifier over 17 classes and 64 time steps, greedy CTC decoding" width="900"></p>

- **Transfer learning** — ResNet-18 initialised with ImageNet weights, truncated after `layer3`; the strides of `layer2` and `layer3` become (2, 1) so that a 64×256 crop yields 64 horizontal positions.
- **Convolutional head** — a 4×1 convolution collapses the height, two 1×3 convolutions (BN, ReLU, dropout 0.2) add local context, a 1×1 convolution scores 17 classes (10 digits, 6 Arabic letters, CTC blank) at each position. There is **no RNN or LSTM**, which keeps the model exportable to ONNX and runnable by OpenCV DNN.
- **CTC** loss aligns the 64 positions with the target text; inference uses greedy decoding. Narrow crops (w/h < 2) are also read as two-line plates and the valid, highest-scoring reading is kept.
- **Training** — PyTorch, NVIDIA GeForce RTX 3050 Laptop GPU, AdamW (weight decay 1e-2), OneCycle schedule (max LR 1e-3 head / 3e-4 backbone), batch 32, up to 300 epochs with early stopping after 100 epochs without improvement, seed 42.
- **Augmentation** — perspective, rotation, brightness/contrast, gamma, greyscale, noise, down/up-sampling, Gaussian or motion blur, JPEG compression:

<p align="center"><img src="docs/assets/augmentation.jpg" alt="Original plate and six augmentations: perspective, rotation, noise, blur, brightness, JPEG compression" width="900"></p>

- **Model selection** — best exact-plate accuracy on validation, ties broken by validation loss: epoch 97, **43/59 (72.9 %)**; training stopped at epoch 197.

<p align="center"><img src="docs/assets/training-curves.png" alt="Training and validation CTC loss, and exact validation accuracy over 197 epochs; epoch 97 selected" width="820"></p>

- **Export** — ONNX opset 11 with softmax included: **13.1 MiB**, versus 235.2 MiB for the YOLOv3 character reader it replaces.

## Experimental results

Both readers are compared with the **same** YOLOv3 detector, the **same** fixed test set and the
**same** registry. The test set was never used for training or model selection. Times are measured
on a laptop CPU with OpenCV DNN.

| Metric | Protocol | YOLOv3 reader (MLPDR) | CNN-CTC reader |
|---|---|---|---|
| Exact plate | OCR only, 30 test crops | 8/30 — 26.7 % | **24/30 — 80.0 %** |
| Arabic letter | OCR only, 30 test crops | 15/30 — 50.0 % | **27/30 — 90.0 %** |
| Serial / region | OCR only, 30 test crops | 9/30 · 15/30 | **25/30 · 28/30** |
| Exact plate | Full pipeline, 31 standard plates (42 images) | 11/31 — 35.5 % | **25/31 — 80.6 %** |
| Plates found in the registry | Full pipeline | 11 | **21** |
| False registry matches | Full pipeline, 42 images | 0 | **0** |
| Reading time per plate | OCR only, mean | 312 ms | **29 ms** |
| Reader weights | — | 235.2 MiB | **13.1 MiB** |

<p align="center"><img src="docs/assets/reader-comparison.png" alt="Bar chart comparing the YOLOv3 and CNN-CTC readers on exact plate, Arabic letter, serial and region (OCR only, 30 crops) and exact plate on the full pipeline (31 plates)" width="760"></p>

- **Statistical precision.** With 30–31 plates, one plate is worth more than 3 points. 95 % Wilson intervals: 80.0 % → [62.7, 90.5]; 26.7 % → [14.2, 44.4]; 80.6 % → [63.7, 90.8].
- **Unseen plates.** The test set shares no image with the development data, but 8 of the 30 test plates show a registration number also photographed in development. On the **22 never-seen plates**, the CNN-CTC reader is exact on **16/22 (72.7 %)** versus 6/22 (27.3 %) for the baseline.
- **Remaining errors** (6/31 on the full pipeline): letter confusion (و read أ), a missing or extra edge digit, the rare letter ط not recognised, one undetected plate. None produced a false identification. Unreadable plates can still receive a format-valid reading, which is why the reading is shown with its scores for human review.
- **Timings.** Reading time is the reader alone on a crop (25 Nov 2026); a re-run on 16 Dec 2026 gave medians of 334.7 ms vs 29.4 ms, and a median full-image processing time of 703.5 ms vs 384.5 ms.
- **Functional tests.** `scripts/e2e_check.py` runs **51 checks** (service health, the 42 test images, malformed inputs) against the running API: 0 failures.

Full protocol and per-plate analysis: [docs/EVALUATION.md](docs/EVALUATION.md).

<p align="center"><img src="docs/assets/reader-errors.jpg" alt="Three real reader errors: و read as أ, 74535 read as 4535, ط not recognised" width="700"><br><sub>Real errors on test crops: و read as أ · first digit missed · rare letter ط not recognised. Photos: Kaggle, A. El Alaoui, CC BY-SA 4.0.</sub></p>

## Getting started

Fully tested on **Windows 11** (Conda, Python 3.8, Node.js 26). On **Ubuntu 22.04** (WSL,
Python 3.10) the backend was tested — dependencies, models, registry, server and the 51 API checks
— while the frontend was built on Windows; the native Linux frontend build has not been tested.
Step-by-step details and troubleshooting: [docs/INSTALLATION.md](docs/INSTALLATION.md).

**Prerequisites**: Python 3.8–3.10 (Conda recommended on Windows), Node.js 20.19+ or 22.12+,
Git, ~300 MB of disk for the models.

```bash
git clone https://github.com/Bjibjihamza/VISIONGUARD.git
cd VISIONGUARD
```

**1. Python environment**

```powershell
# Windows (Conda)
conda create -n visionguard-anpr python=3.8 -y
conda activate visionguard-anpr
python -m pip install -r requirements.txt
```

```bash
# Linux
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

**2. Models** — downloads and verifies the detector (from the MLPDR release) and the CNN-CTC reader (from this repository's release):

```bash
python scripts/download_models.py
```

**3. Demonstration registry** (36 fictitious vehicles):

```bash
python database/seed.py
```

**4. Web interface**

```bash
npm --prefix frontend ci
npm --prefix frontend run build
```

**5. Start**

```bash
python -m backend.app
```

Open **http://127.0.0.1:5000**, drop a vehicle photo (JPG/PNG) and run the analysis. On Windows,
`.\start.ps1` performs steps 3–5 in one command (it expects the Conda environment
`visionguard-anpr`).

**First analysis without the dataset** — any photo of a Moroccan car works; the result is *found*
only if the plate belongs to the demonstration registry. From the command line:

```bash
curl -F "image=@car.jpg" http://127.0.0.1:5000/api/analyze
```

**Automated check** (requires the Kaggle test images, see [data/README.md](data/README.md)):

```bash
python scripts/e2e_check.py --base http://127.0.0.1:5000
```

## Model weights and datasets

Weights are not stored in Git. `scripts/download_models.py` fetches them, checks size and SHA-256,
and places them under `weights/`.

| File | Purpose | Location | Size | Source · licence |
|---|---|---|---|---|
| `yolov3-detection_final.weights` | Plate detector | `weights/detection/` | 246,305,388 B (234.9 MiB) | MLPDR release v1.0.0-beta · MIT |
| `yolov3-detection.cfg` | Detector definition | `weights/detection/` | 8,337 B | MLPDR release · MIT |
| `crnn_resnet18.onnx` | CNN-CTC plate reader | `weights/crnn/` | 13,775,504 B (13.1 MiB) | This repository, release v1.0.0 |
| `charset.txt` | Reader character set | `weights/crnn/` | 22 B | This repository, release v1.0.0 |
| `yolov3-ocr_final.weights` *(optional)* | Baseline character reader | `weights/ocr/` | 246,650,028 B (235.2 MiB) | MLPDR release · MIT |
| `yolov3-ocr.cfg` *(optional)* | Baseline definition | `weights/ocr/` | 9,127 B | MLPDR release · MIT |

SHA-256 checksums, manual download instructions and retraining: [docs/MODELS.md](docs/MODELS.md).
The MLPDR files are read directly from the upstream 683 MB release archive with HTTP range
requests, so only the needed ~235 MB are transferred (`--all` adds the optional baseline).

**Dataset**: download the Kaggle images and build the OCR dataset as described in
[data/README.md](data/README.md). The project's plate transcriptions are included in
`data/plates/` (CC BY-SA 4.0).

## Repository structure

```
VISIONGUARD/
├── backend/                 Flask API and ANPR service
│   ├── app.py               routes /api/health, /api/system, /api/analyze; input validation; serves the UI
│   ├── anpr.py              detection → crop → reading → normalisation → registry lookup
│   ├── registry.py          plate normalisation and exact, parameterised SQLite lookup
│   └── inference/           YOLOv3 detector, YOLOv3 baseline reader, CNN-CTC reader (ONNX)
├── frontend/                React 19 + TypeScript (Vite) web interface
├── database/                registry schema and seed script (fictitious identities)
├── training/                OCR dataset export, CNN-CTC training + ONNX export, evaluation
├── scripts/                 crop preparation, label checks and merge, model download, end-to-end check
├── data/                    dataset instructions and the project's plate transcriptions
├── docs/                    installation, models, training and evaluation guides, figures
├── requirements.txt         application dependencies (pinned; requirements-lock.txt for the full set)
├── start.ps1                Windows launcher
├── LICENSE                  MIT (MLPDR © 2021 Hamza Ezzaoui Rahali, VISIONGUARD © 2026)
└── THIRD_PARTY_NOTICES.md   models, datasets and dependencies
```

## Academic documentation

The scientific report and the presentation (in French) are part of the academic submission and
are delivered directly to the supervising professor; they are not distributed in this repository.
The report covers the overall architecture, the pilot scenario, the validation protocol and the
complete ANPR study, including the limits of the experiments. The technical content needed to
understand, reproduce and evaluate the application is in this README and in [docs/](docs/).

## Team and acknowledgements

Project carried out at the **École Nationale des Sciences Appliquées de Tétouan** (Université
Abdelmalek Essaâdi), Big Data & Artificial Intelligence programme, *Vision par ordinateur* module,
under the supervision of **Pr. Otman AGHZOUT**.

The project was carried out by a team of ten students, each responsible for one area of work:
project scoping and planning · requirements and existing-solutions analysis · functional design
and overall architecture · hardware and IoT study · computer vision and AI · backend, data and
security · data, ANPR development and model training · traffic violations and geolocation ·
platform and validation methodology · results analysis and outlook.

This repository and the ANPR application (data, development and model training) are maintained
by **Hamza Bjibji** ([@Bjibjihamza](https://github.com/Bjibjihamza)).

**Acknowledgements**

- [MLPDR](https://github.com/HamzaEzzRa/MLPDR) by Hamza Ezzaoui Rahali, whose pretrained YOLOv3 models and code are the starting point of this application.
- Ayoub El Alaoui for the [*Moroccan License Plate Detection*](https://www.kaggle.com/datasets/ayoubalaoui0/moroccan-license-plate-detection-yolo-format) dataset.
- Alahyane, El Fakir, Benjelloun and Chairi (UM6P) for the MSDA Moroccan plate dataset and paper.

## Licence

Code: [MIT](LICENSE), preserving the original MLPDR copyright. The plate transcriptions and the
images in `docs/assets/` derived from the Kaggle dataset are under **CC BY-SA 4.0**. The Kaggle
images themselves are not redistributed. Models, datasets and dependencies:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The registry contains only fictitious identities and is not connected to any real vehicle
register. This software is a research prototype: a plate reading is a lead for a human reviewer,
not an identification.
