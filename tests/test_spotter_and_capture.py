"""Unit and integration tests for Iraqi Sign Catalog, HybridSignSpotter, and Capture Studio."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from sign_vision.schema import (
    FACE_PRESENCE_IDX,
    LEFT_BLOCK_START,
    RIGHT_BLOCK_START,
    SCHEMA_VERSION,
    TOTAL_FEATURE_DIM,
    FrameTrackingResult,
    SingleHandData,
)
from sign_vision.translation.catalog import (
    IDLE_LABEL,
    IRAQI_SIGN_CATALOG,
    get_sign_spec,
    list_sign_labels,
)
from sign_vision.translation.dataset import SequenceDatasetStore, load_sequence_dataset
from sign_vision.translation.spotter import (
    HybridSignSpotter,
    evaluate_clip_quality,
    interpolate_short_gaps,
    resample_sequence,
)


def _make_hand(handedness: str, cx: float, cy: float, curl: float = 0.8) -> SingleHandData:
    raw = np.zeros((21, 3), dtype=np.float32)
    raw[:, 0] = cx
    raw[:, 1] = cy
    px = np.zeros((21, 2), dtype=np.int32)
    px[:, 0] = int(cx * 640)
    px[:, 1] = int(cy * 480)
    return SingleHandData(
        handedness=handedness,  # type: ignore[arg-type]
        confidence=0.95,
        raw_landmarks=raw,
        pixel_landmarks=px,
        normalized_landmarks=np.zeros((21, 3), dtype=np.float32),
        bounding_box=(100, 100, 220, 260),
        finger_curls=np.full(5, curl, dtype=np.float32),
    )


def _make_frame_result(
    frame_idx: int,
    *,
    right_xy: tuple[float, float] | None = None,
    left_xy: tuple[float, float] | None = None,
    curl: float = 0.8,
    has_face: bool = True,
) -> FrameTrackingResult:
    vec = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
    left_h = _make_hand("Left", left_xy[0], left_xy[1], curl=curl) if left_xy is not None else None
    right_h = _make_hand("Right", right_xy[0], right_xy[1], curl=curl) if right_xy is not None else None

    if left_h is not None:
        vec[0] = 1.0
        vec[LEFT_BLOCK_START + 3 : LEFT_BLOCK_START + 63] = float(left_xy[0])
        vec[LEFT_BLOCK_START + 63 : LEFT_BLOCK_START + 68] = curl
    if right_h is not None:
        vec[1] = 1.0
        vec[RIGHT_BLOCK_START + 3 : RIGHT_BLOCK_START + 63] = float(right_xy[0])
        vec[RIGHT_BLOCK_START + 63 : RIGHT_BLOCK_START + 68] = curl
    if has_face:
        vec[FACE_PRESENCE_IDX] = 1.0

    return FrameTrackingResult(
        frame_index=frame_idx,
        timestamp_ms=float(frame_idx * 33.333),
        inference_latency_ms=3.5,
        left_hand=left_h,
        right_hand=right_h,
        presence_mask=(1 if left_h is not None else 0, 1 if right_h is not None else 0),
        feature_vector=vec,
        active_backend="tasks",
        schema_version=SCHEMA_VERSION,
    )


def test_iraqi_catalog_has_12_signs_plus_idle() -> None:
    assert len(IRAQI_SIGN_CATALOG) == 13
    labels = list_sign_labels(include_idle=True)
    expected_core = {
        "STOP",
        "WATER",
        "HELLO",
        "STANDING",
        "SITTING",
        "HEAT",
        "COLD",
        "SLEEP",
        "BATHROOM",
        "THANK_YOU",
        "FOOD",
        "HELP",
        IDLE_LABEL,
    }
    assert set(labels) == expected_core
    assert get_sign_spec("thank_you") is not None
    assert get_sign_spec("SLEEP").uses_face is True  # type: ignore[union-attr]
    assert get_sign_spec("STOP").kind == "static"  # type: ignore[union-attr]


def test_interpolate_short_gaps_repairs_brief_dropouts_only() -> None:
    frames = np.zeros((12, TOTAL_FEATURE_DIM), dtype=np.float32)
    for t in range(12):
        frames[t, 1] = 1.0
        frames[t, RIGHT_BLOCK_START + 10] = float(t)
        frames[t, FACE_PRESENCE_IDX] = 1.0

    # Short 2-frame dropout at t=3,4 -> must be repaired
    frames[3:5, 1] = 0.0
    frames[3:5, RIGHT_BLOCK_START : RIGHT_BLOCK_START + 76] = 0.0

    # Long 4-frame dropout at t=7,8,9,10 -> must NOT be repaired (max_gap=3)
    frames[7:11, 1] = 0.0
    frames[7:11, RIGHT_BLOCK_START : RIGHT_BLOCK_START + 76] = 0.0

    repaired, gap_count = interpolate_short_gaps(frames, max_gap=3)
    assert gap_count == 2
    assert repaired[3, 1] == 1.0 and repaired[4, 1] == 1.0
    assert np.isclose(repaired[3, RIGHT_BLOCK_START + 10], 3.0, atol=1e-4)
    assert np.isclose(repaired[4, RIGHT_BLOCK_START + 10], 4.0, atol=1e-4)
    assert np.all(repaired[7:11, 1] == 0.0)


def test_resample_sequence_preserves_binary_flags_and_shape() -> None:
    raw = np.zeros((18, TOTAL_FEATURE_DIM), dtype=np.float32)
    raw[:, 1] = 1.0
    raw[:, FACE_PRESENCE_IDX] = 1.0
    raw[:, RIGHT_BLOCK_START + 5] = np.linspace(0.0, 1.0, 18, dtype=np.float32)
    ts = np.linspace(0.0, 600.0, 18, dtype=np.float64)

    out_frames, out_ts = resample_sequence(raw, target_len=30, timestamps_ms=ts)
    assert out_frames.shape == (30, TOTAL_FEATURE_DIM)
    assert out_ts.shape == (30,)
    assert np.all(np.isin(out_frames[:, 0], [0.0, 1.0]))
    assert np.all(np.isin(out_frames[:, 1], [0.0, 1.0]))
    assert np.all(out_frames[:, 1] == 1.0)
    assert np.isclose(out_frames[0, RIGHT_BLOCK_START + 5], 0.0, atol=1e-4)
    assert np.isclose(out_frames[-1, RIGHT_BLOCK_START + 5], 1.0, atol=1e-4)


def test_hybrid_spotter_captures_dynamic_and_static_signs() -> None:
    spotter = HybridSignSpotter(target_seq_len=30, pre_roll_frames=4, min_frames=8)
    hello_spec = get_sign_spec("HELLO")
    assert hello_spec is not None

    completed = None
    # 5 idle frames, 18 waving frames, 8 hand-dropped frames
    for idx in range(1, 35):
        if idx <= 5 or idx > 23:
            res = _make_frame_result(idx, right_xy=None)
        else:
            cx = 0.55 + 0.09 * np.sin((idx - 5) * 0.6)
            res = _make_frame_result(idx, right_xy=(float(cx), 0.45), curl=0.9)
        ev = spotter.update(res, label="HELLO", sign_spec=hello_spec)
        if ev.completed_clip is not None:
            completed = ev.completed_clip
            break

    assert completed is not None
    assert completed.label == "HELLO"
    assert completed.frames.shape == (30, TOTAL_FEATURE_DIM)
    assert completed.raw_frames.shape[0] >= 12
    assert completed.quality.is_valid
    assert completed.quality.score > 60.0

    # Now test a static held sign (STOP)
    spotter.reset()
    stop_spec = get_sign_spec("STOP")
    assert stop_spec is not None
    static_clip = None
    for idx in range(1, 45):
        res = _make_frame_result(idx, right_xy=(0.55, 0.45), curl=0.95)
        ev = spotter.update(res, label="STOP", sign_spec=stop_spec)
        if ev.completed_clip is not None:
            static_clip = ev.completed_clip
            break

    assert static_clip is not None
    assert static_clip.label == "STOP"
    assert static_clip.frames.shape == (30, TOTAL_FEATURE_DIM)
    assert static_clip.quality.is_valid


def test_quality_gate_rejects_missing_face_on_face_anchored_sign() -> None:
    water_spec = get_sign_spec("WATER")
    assert water_spec is not None and water_spec.uses_face
    raw = np.zeros((20, TOTAL_FEATURE_DIM), dtype=np.float32)
    raw[:, 1] = 1.0  # hand present, but face absent (0.0)
    ts = np.arange(20, dtype=np.float64) * 33.3
    report = evaluate_clip_quality(raw, ts, sign_spec=water_spec)
    assert report.is_valid is False
    assert report.reason == "LOW_FACE_COVERAGE"


def test_sequence_dataset_store_dual_resolution_npz_roundtrip(tmp_path: Path) -> None:
    store = SequenceDatasetStore(tmp_path)
    resampled = np.ones((30, TOTAL_FEATURE_DIM), dtype=np.float32) * 0.25
    resampled[:, 0] = 0.0
    resampled[:, 1] = 1.0
    resampled[:, FACE_PRESENCE_IDX] = 1.0
    raw = np.ones((19, TOTAL_FEATURE_DIM), dtype=np.float32) * 0.25
    raw[:, 0] = 0.0
    raw[:, 1] = 1.0
    raw[:, FACE_PRESENCE_IDX] = 1.0

    clip_path = store.save_clip(
        label="THANK_YOU",
        frames=resampled,
        timestamps_ms=np.linspace(0.0, 900.0, 30),
        raw_frames=raw,
        raw_timestamps_ms=np.linspace(0.0, 900.0, 19),
        extra_metadata={"signer_id": "tester_01", "quality_score": 96.5},
    )
    assert clip_path.exists()
    assert store.count_clips("THANK_YOU") == 1

    # Verify full backward compatibility with load_sequence_dataset()
    X, y, meta = load_sequence_dataset(tmp_path, expected_seq_len=30)
    assert X.shape == (1, 30, TOTAL_FEATURE_DIM)
    assert y.tolist() == ["THANK_YOU"]
    assert meta["schema_version"] == SCHEMA_VERSION

    # Verify dual-resolution raw_frames & extra metadata are preserved inside archive
    with np.load(clip_path, allow_pickle=False) as arc:
        assert "raw_frames" in arc
        assert arc["raw_frames"].shape == (19, TOTAL_FEATURE_DIM)
        assert "raw_timestamps_ms" in arc
        stored_meta = json.loads(str(arc["metadata_json"].item()))
        assert stored_meta["raw_seq_len"] == 19
        assert stored_meta["signer_id"] == "tester_01"
        assert stored_meta["quality_score"] == 96.5


def test_capture_studio_synthetic_headless_end_to_end(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
    from capture_signs import run_capture_studio

    counts = run_capture_studio(
        output_dir=str(tmp_path),
        labels=["HELLO"],
        target_clips=2,
        seq_len=30,
        signer_id="ci_signer",
        synthetic=True,
        headless=True,
        beep=False,
        max_frames=110,
    )
    assert counts["HELLO"] >= 2
    X, y, _ = load_sequence_dataset(tmp_path, expected_seq_len=30)
    assert X.shape[0] >= 2
    assert X.shape[1:] == (30, TOTAL_FEATURE_DIM)
    assert all(lbl == "HELLO" for lbl in y.tolist())
