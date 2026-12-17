# Installation

## Tested configurations

| Platform | Python | Node.js | Scope |
|---|---|---|---|
| Windows 11, Conda | 3.8.20 | 26.14 (npm 11.21) | full: dependencies, models, registry, UI build, server, browser analysis, `e2e_check.py` (51/51) |
| Ubuntu 22.04 (WSL), `venv` | 3.10.12 | — | backend: dependencies, model check, registry, server, API analysis, `e2e_check.py` (51/51), serving a UI built on Windows |

The pinned versions (`numpy 1.24.4`, `opencv-python 4.8.1.78`) support Python 3.8 to 3.11.
The frontend requires Node.js 20.19+ or 22.12+ (Vite 8); its build was tested on Windows only.

## 1. Clone

```bash
git clone https://github.com/Bjibjihamza/VISIONGUARD.git
cd VISIONGUARD
```

## 2. Python environment

**Windows (Conda)**

```powershell
conda create -n visionguard-anpr python=3.8 -y
conda activate visionguard-anpr
python -m pip install -r requirements.txt
```

**Linux (venv)**

```bash
sudo apt install python3-venv      # Debian/Ubuntu, if venv is not available
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` holds the direct dependencies; `requirements-lock.txt` pins the complete set.
Install a single OpenCV distribution (`opencv-python`); `opencv-contrib` or `headless` variants
in the same environment conflict with it.

## 3. Models

```bash
python scripts/download_models.py
```

Expected output ends with four `OK` lines. Inventory, checksums and manual alternatives:
[MODELS.md](MODELS.md).

## 4. Demonstration registry

```bash
python database/seed.py            # creates database/vehicles.sqlite3 (36 fictitious records)
python database/seed.py --reset    # recreate it
```

## 5. Web interface

```bash
npm --prefix frontend ci
npm --prefix frontend run build    # writes frontend/dist, served by Flask
```

## 6. Run

```bash
python -m backend.app
```

Open http://127.0.0.1:5000. The server listens on the local machine only.

| Variable | Default | Effect |
|---|---|---|
| `VG_PORT` | `5000` | listening port |
| `VG_OCR_ENGINE` | `crnn` | `yolov3` selects the MLPDR baseline reader (requires `download_models.py --all`) |

On Windows, `.\start.ps1` checks the models, creates the registry and installs/builds the
interface if needed, then starts the server (Conda environment `visionguard-anpr`;
`-Build` forces a rebuild, `-Ocr yolov3` selects the baseline).

During frontend development, `npm --prefix frontend run dev` starts Vite with a proxy to the API
on port 5000.

## 7. First analysis

In the browser: drop a JPG/PNG vehicle photo, click **Analyser**. Or with the API:

```bash
curl -F "image=@car.jpg" http://127.0.0.1:5000/api/analyze
curl http://127.0.0.1:5000/api/health
curl http://127.0.0.1:5000/api/system
```

The response lists each detected plate with its box, detection score, crop, characters and
probabilities, recognition status (`valid` / `invalid` / `empty`) and lookup status (`found` /
`not_found` / `not_performed`), plus per-stage timings.

## 8. Automated check

Download the Kaggle test images into `data/plates/test/` ([data/README.md](../data/README.md)),
start the server, then:

```bash
python scripts/e2e_check.py --base http://127.0.0.1:5000
```

Expected: `0 failure(s)` after 51 checks.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Missing model file: weights/...` | run `python scripts/download_models.py`, then `--check` |
| `Missing registry ... (run database/seed.py)` | run `python database/seed.py` |
| `/` returns a JSON 404 (`Ressource introuvable`) | the interface is not built: `npm --prefix frontend run build` |
| `UnicodeEncodeError` in a Windows console | set `PYTHONIOENCODING=utf-8` (done by `start.ps1`) |
| `checksum mismatch` | interrupted or altered download; rerun the script (the bad file is discarded) |
