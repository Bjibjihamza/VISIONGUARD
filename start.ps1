# VisionGuard ANPR launcher (Windows PowerShell): one process, one port.
#   .\start.ps1          build the web interface if needed, then serve everything from Flask -> http://127.0.0.1:5000
#   .\start.ps1 -Build   force a rebuild of the web interface first
#   -Ocr crnn (default: CRNN-CTC reader, training/) | yolov3 (original MLPDR character model)
param([switch]$Build, [string]$CondaEnv = "visionguard-anpr", [ValidateSet("crnn", "yolov3")][string]$Ocr = "crnn")

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root

$ocrWeights = if ($Ocr -eq "crnn") { "weights\crnn\crnn_resnet18.onnx" } else { "weights\ocr\yolov3-ocr_final.weights" }
foreach ($f in "weights\detection\yolov3-detection_final.weights", $ocrWeights) {
    if (-not (Test-Path $f)) { throw "Missing model file: $f (see README)" }
}

if (-not (Test-Path "database\vehicles.sqlite3")) {
    conda run -n $CondaEnv python database\seed.py
    if ($LASTEXITCODE -ne 0) { throw "Registry initialization failed" }
}

if (-not (Test-Path "frontend\node_modules")) {
    npm --prefix frontend install
    if ($LASTEXITCODE -ne 0) { throw "npm install failed" }
}

if ($Build -or -not (Test-Path "frontend\dist\index.html")) {
    npm --prefix frontend run build
    if ($LASTEXITCODE -ne 0) { throw "Frontend build failed" }
}

$env:PYTHONIOENCODING = "utf-8"
$env:VG_OCR_ENGINE = $Ocr
Write-Host "VisionGuard: http://127.0.0.1:5000  (Ctrl+C to stop)"
conda run --no-capture-output -n $CondaEnv python -m backend.app
