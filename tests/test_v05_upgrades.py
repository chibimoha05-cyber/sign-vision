"""Verification suite for v0.5.0 upgrades: macOS support, ONNX sequence training, and web/robot server."""

from __future__ import annotations

import py_compile
from pathlib import Path
import time
import numpy as np
import pytest

from sign_vision.engine import SignHandTracker
from sign_vision.platform_utils import (
    can_open_gui,
    find_unicode_font,
    has_arabic,
    select_onnx_providers,
    shape_rtl_text,
)
from sign_vision.runtime import AsyncTrackerWorker
from sign_vision.schema import FACE_PRESENCE_IDX, LEFT_BLOCK_START, RIGHT_BLOCK_START, TOTAL_FEATURE_DIM
from sign_vision.translation import (
    REST_LABEL,
    SequenceModelTrainer,
    SequenceSignClassifier,
    StaticSignClassifier,
    augment_sequence_clip,
    load_sign_classifier,
)


def test_all_example_scripts_compile_cleanly() -> None:
    """Ensures no syntax errors (like stray Unicode characters before shebangs) exist in examples/."""
    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    scripts = sorted(examples_dir.glob("*.py"))
    assert len(scripts) >= 6
    for script in scripts:
        py_compile.compile(str(script), doraise=True)


def test_platform_utils_gui_arabic_and_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies cross-platform GUI detection (including macOS darwin), Arabic RTL shaping, and ONNX providers."""
    assert can_open_gui(headless=True) is False

    monkeypatch.setattr("sys.platform", "darwin")
    assert can_open_gui(headless=False) is True

    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert can_open_gui(headless=False) is False
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert can_open_gui(headless=False) is True

    assert has_arabic("مرحباً") is True
    assert has_arabic("HELLO") is False
    shaped = shape_rtl_text("مرحباً")
    assert shaped != "مرحباً"  # reshaped + BiDi reordered for non-HarfBuzz Pillow rendering
    assert shape_rtl_text("HELLO") == "HELLO"

    assert find_unicode_font() is not None
    providers = select_onnx_providers("auto")
    assert "CPUExecutionProvider" in providers


def test_engine_disable_gestures_and_async_worker() -> None:
    """Verifies opt-out gesture skipping and shared AsyncTrackerWorker lifecycle."""
    frame = np.full((360, 480, 3), 24, dtype=np.uint8)
    with SignHandTracker(max_num_hands=1, enable_face_tracking=False, enable_gestures=False) as tracker:
        assert tracker.enable_gestures is False
        with AsyncTrackerWorker(tracker) as worker:
            worker.submit(frame, 100.0)
            deadline = time.perf_counter() + 3.0
            res = None
            seq = 0
            while time.perf_counter() < deadline:
                res, seq, _ = worker.get_latest()
                if res is not None and seq >= 1:
                    break
                time.sleep(0.02)
            assert res is not None
            assert seq >= 1
            assert res.feature_vector.shape == (TOTAL_FEATURE_DIM,)


def test_static_classifier_leak_free_group_validation() -> None:
    """Verifies StaticSignClassifier uses StratifiedGroupKFold when signer/session groups are supplied."""
    rng = np.random.default_rng(19)
    X_rows, y_rows, groups = [], [], []
    for cls_i, lbl in enumerate(["HELLO", "STOP", REST_LABEL]):
        for signer_i in range(4):
            for _ in range(10):
                v = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
                v[1] = 1.0
                v[RIGHT_BLOCK_START + 3 : RIGHT_BLOCK_START + 76] = cls_i * 0.5 + rng.normal(0.0, 0.04, size=73)
                X_rows.append(v)
                y_rows.append(lbl)
                groups.append(f"signer_{signer_i}")

    clf = StaticSignClassifier()
    report = clf.fit(np.stack(X_rows), y_rows, groups=groups, model_type="rf", random_state=42)
    assert report["evaluation_strategy"] == "stratified_group"
    assert report["val_accuracy"] >= 0.90


def test_sequence_augmentation_preserves_schema_invariants() -> None:
    """Verifies biomechanical clip augmentation keeps wrist at origin and absent blocks zeroed."""
    rng = np.random.default_rng(5)
    clip = np.zeros((30, TOTAL_FEATURE_DIM), dtype=np.float32)
    clip[:, 1] = 1.0  # Right hand only; Left hand absent
    clip[:, RIGHT_BLOCK_START + 3 : RIGHT_BLOCK_START + 63] = 0.25
    clip[:, RIGHT_BLOCK_START + 63 : RIGHT_BLOCK_START + 68] = 0.7
    clip[:, FACE_PRESENCE_IDX] = 1.0

    aug = augment_sequence_clip(clip, rng)
    assert aug.shape == (30, TOTAL_FEATURE_DIM)
    assert np.all(np.isfinite(aug))
    assert np.all(aug[:, 0] == 0.0)
    assert np.all(aug[:, LEFT_BLOCK_START : LEFT_BLOCK_START + 76] == 0.0)
    np.testing.assert_allclose(aug[:, RIGHT_BLOCK_START : RIGHT_BLOCK_START + 3], 0.0)


def test_sequence_trainer_onnx_export_parity_and_autoload(tmp_path: Path) -> None:
    """Verifies dynamic sequence training, signer-grouped CV, ONNX export parity, and predict_clip."""
    rng = np.random.default_rng(101)
    labels = ["HELLO", "WATER", "THANK_YOU", "_IDLE_"]
    X_list, y_list, g_list = [], [], []

    for lbl in labels:
        for signer_i in range(3):
            for _ in range(5):
                clip = np.zeros((30, TOTAL_FEATURE_DIM), dtype=np.float32)
                clip[:, 1] = 1.0
                clip[:, FACE_PRESENCE_IDX] = 1.0
                t = np.linspace(0.0, 1.0, 30, dtype=np.float32)[:, None]
                if lbl == "HELLO":
                    clip[:, RIGHT_BLOCK_START + 3 : RIGHT_BLOCK_START + 63] = 0.25 * np.sin(6.0 * np.pi * t)
                elif lbl == "WATER":
                    clip[:, 165:175] = 0.15 + 0.05 * t
                elif lbl == "THANK_YOU":
                    clip[:, RIGHT_BLOCK_START + 3 : RIGHT_BLOCK_START + 63] = -0.3 + 0.6 * t
                    clip[:, 165:175] = 0.2 + 0.8 * t
                else:
                    clip[:, RIGHT_BLOCK_START + 3 : RIGHT_BLOCK_START + 63] = 0.02
                clip[:, RIGHT_BLOCK_START + 3 : RIGHT_BLOCK_START + 63] += rng.normal(0.0, 0.02, size=(30, 60)).astype(np.float32)
                X_list.append(clip)
                y_list.append(lbl)
                g_list.append(f"signer_{signer_i}")

    X = np.stack(X_list, axis=0)
    bundle_dir = tmp_path / "iraqi_seq_onnx"
    trainer = SequenceModelTrainer(arch="temporal_mlp", augment_copies=1, max_iter=150, random_state=42)
    report = trainer.train_and_export(X, y_list, bundle_dir, groups=g_list, n_splits=3)

    assert report["evaluation_strategy"] == "stratified_group_3fold"
    assert report["cv_macro_f1"] >= 0.90
    assert report["onnx_max_parity_error"] < 1e-3
    assert (bundle_dir / "model.onnx").exists()
    assert (bundle_dir / "metadata.json").exists()
    assert (bundle_dir / "evaluation_report.json").exists()

    loaded = load_sign_classifier(bundle_dir)
    assert isinstance(loaded, SequenceSignClassifier)
    pred = loaded.predict_sequence(X[0])
    assert pred.label == "HELLO"
    assert pred.confidence > 0.70

    # Test variable-length clip resampling + dropout repair via predict_clip
    var_clip = X[0][:22].copy()
    var_clip[10, 1] = 0.0  # 1-frame dropout
    pred_clip = loaded.predict_clip(var_clip)
    assert pred_clip.label == "HELLO"


def test_sequence_trainer_group_cv_missing_class_fallback(tmp_path: Path) -> None:
    """Falls back to clip-level StratifiedKFold if signer grouping leaves a train fold missing a class."""
    pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(7)
    X_list, y_list, g_list = [], [], []
    # signer_0 only has HELLO, signer_1 only has WATER -> group split would omit a class in train fold
    for lbl, signer in (("HELLO", "signer_0"), ("WATER", "signer_1")):
        for _ in range(4):
            clip = np.zeros((12, TOTAL_FEATURE_DIM), dtype=np.float32)
            clip[:, 1] = 1.0
            clip[:, RIGHT_BLOCK_START + 3 : RIGHT_BLOCK_START + 63] = (0.3 if lbl == "HELLO" else -0.3) + rng.normal(
                0.0, 0.02, size=(12, 60)
            ).astype(np.float32)
            X_list.append(clip)
            y_list.append(lbl)
            g_list.append(signer)

    trainer = SequenceModelTrainer(arch="temporal_mlp", augment_copies=0, max_iter=60, random_state=42)
    report = trainer.train_and_export(np.stack(X_list, axis=0), y_list, tmp_path / "fallback_onnx", groups=g_list, n_splits=2)
    assert report["evaluation_strategy"].startswith("stratified_clip_")
    assert (tmp_path / "fallback_onnx" / "model.onnx").exists()


def test_robot_web_server_api_and_websocket(tmp_path: Path) -> None:
    """Verifies FastAPI Studio & Robot API endpoints and WebSocket telemetry in synthetic mode."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from sign_vision.server import SignVisionServiceConfig, create_app

    clips_dir = tmp_path / "clips"
    cfg = SignVisionServiceConfig(
        synthetic=True,
        enable_face_tracking=False,
        prototypes_path=str(tmp_path / "proto.npz"),
        capture_dir=str(clips_dir),
    )
    app = create_app(config=cfg)

    with TestClient(app) as client:
        assert app.state.service.is_running is True

        # Allow a moment for synthetic worker loop to emit first frame
        time.sleep(0.25)

        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "<title>SignVision</title>" in r_idx.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        hdata = r_health.json()
        assert hdata["status"] == "ok"
        assert hdata["synthetic"] is True

        r_cat = client.get("/api/catalog")
        assert r_cat.status_code == 200
        assert not clips_dir.exists()  # GET /api/catalog must stay read-only
        signs = r_cat.json()["signs"]
        assert len(signs) == 12
        assert any(s["label"] == "THANK_YOU" and s["name_ar"] == "شكراً" for s in signs)

        r_asset = client.get("/assets/signs/HELLO.png")
        assert r_asset.status_code == 200
        assert r_asset.headers["content-type"].startswith("image/png")

        r_ctrl = client.post("/api/controls", json={"show_hands": False, "language": "both"})
        assert r_ctrl.status_code == 200
        assert r_ctrl.json()["controls"]["show_hands"] is False
        assert r_ctrl.json()["controls"]["language"] == "both"

        r_teach = client.post("/api/teach/HELLO")
        assert r_teach.status_code == 200
        assert r_teach.json()["status"] == "armed"

        r_bad_teach = client.post("/api/teach/NOT_A_SIGN")
        assert r_bad_teach.status_code == 400

        with client.websocket_connect("/ws/events") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "telemetry"
            assert msg["state"]["running"] is True
            assert "hands" in msg["state"]
