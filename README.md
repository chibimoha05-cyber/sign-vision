# SignVision: Real-Time Biomechanical Hand & Face Sign Translation Engine

<p align="center">
  <b>Production-Grade Perception, Symmetric 182-D Hand + Face Spatial Features (<code>v4_182</code>), Non-Manual Grammatical Markers, and Hybrid Real-Time Sign Language Translation</b>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg?style=flat-square&logo=python&logoColor=white" alt="Python Version"></a>
  <a href="https://github.com/chibimoha05-cyber/sign-vision"><img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-0078D6.svg?style=flat-square&logo=windows&logoColor=white" alt="Platform"></a>
  <img src="https://img.shields.io/badge/Version-0.4.0-informational.svg?style=flat-square" alt="Version">
  <img src="https://img.shields.io/badge/Feature%20Contract-182--D%20v4__182-orange.svg?style=flat-square" alt="Feature Contract">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg?style=flat-square" alt="License"></a>
</p>

---

## Overview

**SignVision** is a low-latency computer vision, biomechanical kinematics, selective facial spatial context, and hybrid sign language translation framework built in pure Python for both desktop preview and embedded robot deployment (`src/sign_vision/` is strictly UI-agnostic).

Key capabilities:
- **Zero-Lag Threaded Camera Acquisition** (`ThreadedCamera`): V4L2 MJPG on Linux (bright auto-exposure by default, opt-in `--anti-blur`, clean auto-exposure restore on exit) and DirectShow/MSMF on Windows.
- **Dual-Mode Hand Tracking & Spatial Disambiguation** (`SignHandTracker`): MediaPipe Tasks (`RunningMode.VIDEO` + cooldown-gated `RunningMode.IMAGE` recovery), inter-hand OKS/IoU NMS, bipartite Left/Right identity locking, and lazy-loaded optional RTMPose SimCC fallback.
- **Selective 33-Point Anatomical Face Mesh & Non-Manual Grammatical Markers** (`FaceContextTracker`): Extracts 33 verified anatomical face landmarks (grouped across 6 zones: forehead/temples, eyebrows/eyes, nose, mouth contour, chin/jawline, ears/cheeks) and 7 compact grammatical markers in a concurrent GIL-released worker thread on downscaled `320px` RGB frames — high-precision multi-point proximity without raw 478-point identity overfitting.
- **Scale- & Position-Invariant Hand-to-Face Place of Articulation**: Anchors hand vectors at the nose tip and normalizes by forehead-to-chin scale across 6 canonical facial zones (`forehead`, `eyes`, `nose`, `mouth`, `chin`, `ear`).
- **Frozen Canonical Feature Contract (`v4_182`)**: Deterministic `182`-float (`float32`) vector (`Hands 154 + Face/Spatial/NMM 28 = 182`).
- **Hybrid Translation Layer (`sign_vision.translation`)**: Unified static CSV + dynamic sequence `.npz` dataset I/O, pluggable scikit-learn static classifier + ONNX sequence adapter, anti-flicker temporal hold decoder, UTF-8 / Arabic sentence builder, and non-blocking TTS hook.

---

## Frozen Feature Vector Contract (`SCHEMA_VERSION = "v4_182"`)

Every processed frame produces a validated, NaN-free vector $\mathbf{v} \in \mathbb{R}^{182}$ (`dtype=float32`):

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
Total: 182 float32 features  (Legacy build_feature_vector_v1/v2/v3 helpers preserved)
```

> **Backend & Schema Compatibility Guard:** Datasets and model bundles stamp `trained_backend` (`"tasks"` vs `"rtmpose"`) and `schema_version` (`"v4_182"`). Running with `--no-face` disables `FaceLandmarker` and deterministically zero-pads `[154..181]` while keeping the exact `182-D` contract intact.

---

## Installation

```bash
git clone https://github.com/chibimoha05-cyber/sign-vision.git
cd sign-vision

python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Optional RTMPose SimCC backend:
```bash
pip install -e ".[rtmpose]"
```

---

## Team 3-Command Translation Workflow

### 1. Record Labeled Sign Datasets (Static CSV & Dynamic `.npz` Clips)
```bash
# Static single-frame sign samples (182-D CSV + JSON manifest):
python examples/record_dataset.py --mode static --label "HELLO" --samples 120 --output data/static/signs.csv
python examples/record_dataset.py --mode static --label "_REST_" --samples 120 --output data/static/signs.csv

# Dynamic temporal sign clips ((30, 182) .npz archives):
python examples/record_dataset.py --mode sequence --label "THANK_YOU" --clips 20 --seq-len 30 --output-dir data/sequences
```
*(Add `--max-hands 1` for fast single-hand capture or `--no-face` to skip face tracking.)*

### 2. Train & Evaluate Static Sign Classifier
```bash
python examples/train_classifier.py --data data/static/signs.csv --model auto --output-dir models/sign_classifier
```

### 3. Launch Live Sign Language Translator
```bash
python examples/translator_app.py --model models/sign_classifier --camera 0
```
*Live Hotkeys (`translator_app.py` & `demo.py`):*
- `f`: Toggle selective 8-anchor face & hand-to-face proximity tether overlay
- `h`: Toggle hand landmarks (`translator_app.py`) | `k`: Toggle kinematics & NMM readout (`demo.py`)
- `e` / `[` / `]`: Toggle anti-blur shutter / adjust exposure
- `Space` / `Backspace` / `c`: Space / undo token / clear transcript (`translator_app.py`)
- `q` / `ESC`: Exit cleanly (restoring hardware auto-exposure)

---

## Verification & Test Suite

```bash
.venv/bin/pytest -v
```

---

## Repository Structure

```text
sign-vision/
├── pyproject.toml                        # Package metadata (v0.4.0) & optional extras
├── requirements.txt                      # Synchronized cross-platform dependencies
├── examples/
│   ├── demo.py                           # Real-time hand & face diagnostic HUD
│   ├── record_dataset.py                 # Static CSV & dynamic .npz dataset recorder
│   ├── train_classifier.py               # Stratified static classifier trainer & evaluator
│   └── translator_app.py                 # Clean live translator preview (UTF-8/Arabic ROI)
├── models/
│   ├── hand_landmarker.task              # MediaPipe HandLandmarker asset (7.5 MB)
│   └── face_landmarker.task              # MediaPipe FaceLandmarker asset (3.6 MB)
├── src/sign_vision/
│   ├── __init__.py                       # Public API exports (v0.4.0)
│   ├── backends.py                       # Optional lazy-loaded RTMPose SimCC backend
│   ├── capture.py                        # Zero-lag multi-threaded camera acquisition
│   ├── engine.py                         # Core hand + parallel face tracker & overlays
│   ├── face.py                           # Selective 8-anchor face tracker & spatial relations
│   ├── gestures.py                       # Rule-based gesture recognizers & state machine
│   ├── kinematics.py                     # Bone rigidity, curls, splays, pinches
│   ├── schema.py                         # Frozen 182-D v4_182 data contracts
│   ├── transforms.py                     # Vectorized One-Euro filter & spatial normalizer
│   └── translation/
│       ├── __init__.py                   # Translation subpackage exports
│       ├── dataset.py                    # StaticDatasetStore (CSV) & SequenceDatasetStore (.npz)
│       ├── classifier.py                 # StaticSignClassifier, SequenceBuffer & ONNX adapter
│       └── decoder.py                    # TemporalSignDecoder, SentenceBuilder & SpeechHook
└── tests/
    ├── test_engine.py
    ├── test_face_spatial.py
    ├── test_gestures.py
    ├── test_kinematics.py
    ├── test_transforms.py
    └── test_translation_pipeline.py
```

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) file for details.
