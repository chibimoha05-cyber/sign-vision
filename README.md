# SignVision: Real-Time Sign Language & Robotics Vision Engine

<p align="center">
  <b>Biomechanical Hand &amp; 33-Point Face Tracking (<code>v4_182</code>), Dynamic ONNX Sequence Translation, Iraqi Sign Language Studio, and Robot Telemetry API</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg?style=flat-square&logo=python&logoColor=white" alt="Python Version">
  <img src="https://img.shields.io/badge/Platform-macOS%20Apple%20Silicon%20%7C%20Linux%20%7C%20Windows-111827.svg?style=flat-square" alt="Platform">
  <img src="https://img.shields.io/badge/Version-0.5.0-34e0a1.svg?style=flat-square" alt="Version">
  <img src="https://img.shields.io/badge/Feature%20Contract-182--D%20v4__182-f5a623.svg?style=flat-square" alt="Feature Contract">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg?style=flat-square" alt="License"></a>
</p>

---

## What's Inside

**SignVision** is a cross-platform sign language perception and translation engine built for laptops (including **Apple Silicon MacBooks** via LiteRT Metal GPU + ONNXRuntime) and **headless robots / smart cameras** (Raspberry Pi, Jetson, Linux mini-PCs):

- **Web Studio & Robot Telemetry Server (`sign-vision serve`)**: Headless-capable FastAPI server streaming low-latency MJPEG video (`/stream/mjpeg`), real-time 20 Hz WebSocket sign events (`/ws/events`), full Arabic/English RTL captioning, clickable 12-sign Iraqi reference deck, and one-click personal style teaching.
- **Native macOS / Linux / Windows Support**: Clean `AVFoundation` (macOS), `V4L2` (Linux), and `DSHOW/MSMF` (Windows) camera pipelines, `run_macos.sh` with `uv` Python 3.12 pinning, Arabic RTL shaping (`arabic-reshaper` + `python-bidi`), and macOS native Arabic TTS (`say -v Majed`).
- **Frozen `v4_182` Feature Contract**: 182 `float32` biomechanical features per frame — two symmetric hands (154-D: normalized 3D landmarks, finger curls, splays, pinches) + 33-point selective anatomical face mesh (28-D: nose-anchored offsets, 6-zone hand-to-face distances, and 7 non-manual markers).
- **Dynamic Sequence ONNX Trainer (`sign-vision train-seq`)**: Trains temporal sign models over recorded `(N, 30, 182)` `.npz` clips using leak-free signer-grouped cross-validation (`StratifiedGroupKFold`), biomechanical clip augmentation, and zero-dependency self-contained **ONNX opset-13 export** (`< 0.1 ms` inference on M1 CPU; optional PyTorch 1D-TCN via `.[train]`).

---

## Quick Start

### macOS (Apple Silicon M1/M2/M3/M4 & Intel)
```bash
./run_macos.sh
```
That automatically sets up a Python 3.12 `.venv` (via `uv` if installed), installs dependencies, and launches **SignVision Web Studio** at `http://127.0.0.1:8000`.

### Manual Setup (macOS / Linux / Windows)
```bash
uv venv --python 3.12 .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate
uv pip install -r requirements.txt
uv pip install -e ".[web]"

sign-vision doctor                 # Verify hardware, fonts, Arabic voice, and providers
```

Optional extras:
```bash
pip install -e ".[train]"          # PyTorch 1D-TCN sequence trainer (MPS / CUDA / CPU)
pip install -e ".[rtmpose]"        # Optional RTMPose SimCC backend
```

---

## Unified CLI Commands (`sign-vision`)

| Command | Purpose |
| :--- | :--- |
| `sign-vision serve` | Launch Web Studio UI + Robot WebSocket/MJPEG server (`--host 0.0.0.0` for LAN/robot) |
| `sign-vision live` | Launch OpenCV Live Iraqi Sign Card Viewer (12 signs + personal teaching) |
| `sign-vision capture` | Record `(30, 182)` `.npz` dynamic clips with `HybridSignSpotter` quality gating |
| `sign-vision train-seq --data data/iraqi_signs` | Train & export dynamic ONNX sequence model (`model.onnx` + `metadata.json`) |
| `sign-vision train-static --data data/static/signs.csv` | Train static single-frame classifier (`model.joblib` + `metadata.json`) |
| `sign-vision translate --model models/iraqi_sequence` | Run live translator (auto-loads `.onnx` sequence or `.joblib` static models) |
| `sign-vision demo` | Launch raw landmark, face-zone, and finger-curl diagnostic HUD |
| `sign-vision doctor` | Inspect OS, Apple Silicon/Metal status, fonts, Arabic voice, and ONNX providers |

---

## Deploying on a Robot or Smart Camera

Run headless on the robot/camera board:
```bash
sign-vision serve --host 0.0.0.0 --port 8000 --no-browser --speak
```
- **Monitor from any laptop / tablet / phone on Wi-Fi**: open `http://<robot-ip>:8000`
- **Subscribe from robot control code (Python / ROS2 / ESP32 bridge)**:
  - `GET /api/health` — FPS, latency, backend, delegate
  - `GET /api/state` — current sign, Arabic/English translation, hand/face presence, NMMs
  - `WS /ws/events` — real-time JSON telemetry + instant `committed_event` triggers
  - `GET /stream/mjpeg` — annotated live video stream

---

## Frozen Feature Vector Contract (`SCHEMA_VERSION = "v4_182"`)

```text
Index Range    Dim   Feature Description                                         Bounds
────────────────────────────────────────────────────────────────────────────────────────────
[0 .. 1]         2   Hand presence flags [has_left, has_right]                   {0.0, 1.0}
[2 .. 77]       76   Left Hand Symmetric Block (all 0.0 if absent):
  [2 .. 64]     63     Normalized 3D landmarks (21 × 3), wrist-origin scaled     [-1.0, 1.0]
  [65 .. 69]     5     Finger curl ratios [Thumb, Index, Middle, Ring, Pinky]    [0.0, 1.0]
  [70 .. 73]     4     Finger splays [Thumb-Idx, Idx-Mid, Mid-Ring, Ring-Pinky]  [0.0, π] rad
  [74 .. 77]     4     Pinch distances [Thumb-Idx, Thumb-Mid, -Ring, -Pinky]     [0.0, 1.0]
[78 .. 153]     76   Right Hand Symmetric Block (identical layout, 0.0 if absent)
[154]            1   Face presence flag (has_face)                               {0.0, 1.0}
[155 .. 164]    10   Left Hand-to-Face Spatial Block (0.0 if !has_face or !has_left):
  [155 .. 158]   4     Nose-anchored relative XY [palm_dx, palm_dy, idx_dx, idx_dy] [-4.0, 4.0]
  [159 .. 164]   6     Min zone distances [forehead, eyes, nose, mouth, chin, ear]  [0.0, 4.0]
[165 .. 174]    10   Right Hand-to-Face Spatial Block (identical symmetric layout)
[175 .. 181]     7   Non-Manual Grammatical Markers (0.0 if !has_face):
                       [brow_raise, brow_furrow, mouth_open, mouth_pucker,
                        head_yaw, head_pitch, head_roll]                         [-1.0, 1.0]
────────────────────────────────────────────────────────────────────────────────────────────
Total: 182 float32 features  (v1/v2/v3 builders preserved for backward compatibility)
```

---

## Repository Structure

```text
sign-vision/
├── pyproject.toml                        # Package metadata (v0.5.0), extras & `sign-vision` CLI
├── requirements.txt                      # Cross-platform dependencies
├── run_macos.sh / run_linux.sh / run_windows.bat
├── assets/iraqi_signs/                   # 12 Iraqi Sign Language reference cards (.png)
├── examples/
│   ├── live_signs.py                     # OpenCV Live Iraqi Sign Card Viewer
│   ├── capture_signs.py                  # Smart Capture Studio (HybridSignSpotter)
│   ├── train_sequence.py                 # Dynamic ONNX sequence trainer CLI
│   ├── train_classifier.py               # Static sklearn CSV trainer CLI
│   ├── translator_app.py                 # Live translator (ONNX + joblib + Arabic RTL)
│   ├── record_dataset.py                 # Static CSV & dynamic .npz dataset recorder
│   └── demo.py                           # Raw landmark & kinematics diagnostic HUD
├── src/sign_vision/
│   ├── cli.py                            # Unified `sign-vision` command dispatcher
│   ├── platform_utils.py                 # macOS/Linux/Win GUI, Arabic RTL, Majed TTS, ONNX EPs
│   ├── capture.py                        # Multi-threaded camera capture (AVFoundation/V4L2/DSHOW)
│   ├── engine.py                         # Hand + parallel face tracker & association engine
│   ├── rendering.py                      # Decoupled OpenCV skeletal & HUD renderer
│   ├── runtime.py                        # Shared single-slot AsyncTrackerWorker
│   ├── face.py                           # 33-point face mesh & 6-zone proximity engine
│   ├── kinematics.py                     # Finger curls, splays, pinches, binary masks
│   ├── gestures.py                       # Optional rule-based gesture state machine
│   ├── schema.py                         # Frozen v4_182 data contracts
│   ├── transforms.py                     # Vectorized One-Euro filter & normalizer
│   ├── backends.py                       # Optional RTMPose SimCC backend
│   ├── server/                           # Robot-ready FastAPI + WebSocket + MJPEG Studio UI
│   └── translation/
│       ├── catalog.py                    # 12 Iraqi signs + _IDLE_ metadata (AR + EN)
│       ├── dataset.py                    # Static CSV & dynamic .npz I/O with signer metadata
│       ├── classifier.py                 # StaticSignClassifier, SequenceSignClassifier & auto-loader
│       ├── onnx_export.py                # Zero-dependency ONNX opset-13 temporal graph exporter
│       ├── sequence_trainer.py           # Leak-free CV trainer + biomechanical augmentation
│       ├── spotter.py                    # HybridSignSpotter, gap interpolation & quality gate
│       ├── iraqi_live.py                 # Real-time Iraqi sign recognizer + personal templates
│       └── decoder.py                    # TemporalSignDecoder, SentenceBuilder & Arabic SpeechHook
└── tests/                                # Comprehensive unit, spatial, ONNX, and server tests
```

## Verification

```bash
.venv/bin/pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
