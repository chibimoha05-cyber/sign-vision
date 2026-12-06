"""End-to-end pipeline and synthetic benchmark tests for SignHandTracker."""

from __future__ import annotations

import os
import sys
import time
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from sign_vision.schema import SCHEMA_VERSION, TOTAL_FEATURE_DIM, FrameTrackingResult
from sign_vision.engine import SignHandTracker


@pytest.fixture
def synthetic_frame() -> np.ndarray:
    """Generates a synthetic 720p BGR test frame with geometric shapes."""
    frame = np.full((720, 1280, 3), (30, 35, 42), dtype=np.uint8)
    return frame


def test_tracker_pipeline_synthetic_sequence(synthetic_frame: np.ndarray) -> None:
    """Processes 60 sequential synthetic frames and verifies pipeline integrity and timing."""
    tracker = SignHandTracker(enable_smoothing=True)

    try:
        latencies = []
        last_timestamp = -1.0

        for idx in range(60):
            simulated_ts = (idx + 1) * 16.666
            result = tracker.process_frame(synthetic_frame, timestamp_ms=simulated_ts)

            assert isinstance(result, FrameTrackingResult)

            assert result.frame_index == idx + 1

            assert result.timestamp_ms > last_timestamp
            last_timestamp = result.timestamp_ms

            assert result.inference_latency_ms >= 0.0
            latencies.append(result.inference_latency_ms)

            assert result.feature_vector.shape == (TOTAL_FEATURE_DIM,)
            assert result.feature_vector.dtype == np.float32
            assert not np.any(np.isnan(result.feature_vector))
            assert not np.any(np.isinf(result.feature_vector))

            assert len(result.presence_mask) == 2
            assert result.presence_mask[0] in (0, 1)
            assert result.presence_mask[1] in (0, 1)

            annotated = tracker.draw_overlays(synthetic_frame, result, draw_hud=True)
            assert annotated.shape == synthetic_frame.shape
            assert annotated.dtype == np.uint8

        avg_latency = sum(latencies) / len(latencies)
        assert avg_latency < 100.0, f"Average latency too high: {avg_latency:.2f}ms"

    finally:
        tracker.close()


def test_tracker_context_manager(synthetic_frame: np.ndarray) -> None:
    """Verifies that SignHandTracker works reliably within a context manager."""
    with SignHandTracker(enable_smoothing=False) as tracker:
        result = tracker.process_frame(synthetic_frame)
        assert result.frame_index == 1
        assert result.feature_vector.shape == (TOTAL_FEATURE_DIM,)

    assert tracker._tasks_landmarker is None
    assert tracker._solutions_hands is None


def test_dual_backend_fallback_or_selection() -> None:
    """Verifies backend initialization and automatic fallback logic."""
    import mediapipe as mp

    tracker = SignHandTracker(preferred_backend="solutions")
    try:
        if hasattr(mp, "solutions"):
            assert tracker.active_backend_name == "solutions"
        else:
            assert tracker.active_backend_name == "tasks"
    finally:
        tracker.close()


def test_handedness_anti_flip_protection() -> None:
    """Verifies that temporary 1-2 frame handedness label flips from MediaPipe are suppressed."""
    tracker = SignHandTracker()

    try:
        raw_lm = np.zeros((21, 3), dtype=np.float32)
        raw_lm[:, 0] = 0.65
        raw_lm[:, 1] = 0.55
        det_right = [{"handedness": "Right", "confidence": 0.90, "landmarks": raw_lm}]

        l1, r1 = tracker._associate_and_stabilize_hands(det_right)
        assert r1 is not None and r1["handedness"] == "Right"
        tracker._build_hand_data(r1, "Right", (480, 640), 0.033)
        assert tracker._tracks["Right"].is_locked is True

        det_flip = [{"handedness": "Left", "confidence": 0.82, "landmarks": raw_lm + 0.005}]
        l2, r2 = tracker._associate_and_stabilize_hands(det_flip)

        assert r2 is not None and r2["handedness"] == "Right"
        assert l2 is None

    finally:
        tracker.close()


def test_temporal_occlusion_coasting() -> None:
    """Verifies that tracker coasts through a 2-frame dropout and resets after max_coast_frames."""
    tracker = SignHandTracker(max_coast_frames=3)

    try:
        raw_lm = np.zeros((21, 3), dtype=np.float32)
        raw_lm[0] = [0.5, 0.5, 0.0]
        det = {"handedness": "Right", "confidence": 0.90, "landmarks": raw_lm}

        h1 = tracker._build_hand_data(det, "Right", (480, 640), 0.033)
        assert h1 is not None
        assert h1.is_coasting is False
        assert h1.confidence == 0.90

        h2 = tracker._build_hand_data(None, "Right", (480, 640), 0.066)
        assert h2 is not None
        assert h2.is_coasting is True
        assert h2.confidence < 0.90

        h3 = tracker._build_hand_data(None, "Right", (480, 640), 0.099)
        assert h3 is not None
        assert h3.is_coasting is True

        h4 = tracker._build_hand_data(None, "Right", (480, 640), 0.132)
        assert h4 is not None
        assert h4.is_coasting is True

        h5 = tracker._build_hand_data(None, "Right", (480, 640), 0.165)
        assert h5 is None
        assert tracker._tracks["Right"].is_locked is False

    finally:
        tracker.close()


def test_inter_hand_nms_phantom_duplicate_suppression() -> None:
    """Verifies that Inter-Hand OKS NMS suppresses phantom duplicate skeletons on the same hand."""
    hand_pts = np.zeros((21, 3), dtype=np.float32)
    for i in range(21):
        hand_pts[i] = [0.50 + i * 0.005, 0.50 + i * 0.008, 0.0]

    duplicate_pts = hand_pts.copy() + 0.003

    detections = [
        {"handedness": "Left", "confidence": 0.85, "landmarks": hand_pts},
        {"handedness": "Right", "confidence": 0.94, "landmarks": duplicate_pts},
    ]

    survivors = SignHandTracker._apply_inter_hand_nms(detections)

    assert len(survivors) == 1
    assert survivors[0]["confidence"] == 0.94
    assert survivors[0]["handedness"] == "Right"

    left_pts = hand_pts.copy()
    left_pts[:, 0] -= 0.25
    right_pts = hand_pts.copy()
    right_pts[:, 0] += 0.25

    distinct_detections = [
        {"handedness": "Left", "confidence": 0.90, "landmarks": left_pts},
        {"handedness": "Right", "confidence": 0.92, "landmarks": right_pts},
    ]

    distinct_survivors = SignHandTracker._apply_inter_hand_nms(distinct_detections)
    assert len(distinct_survivors) == 2, "Distinct two hands should NOT be suppressed"


def test_fast_motion_no_frozen_coasting() -> None:
    """Verifies that the tracker never freezes a static skeleton in mid-air during high-speed motion."""
    tracker = SignHandTracker(max_coast_frames=1)

    try:
        raw_lm = np.zeros((21, 3), dtype=np.float32)
        raw_lm[0] = [0.20, 0.50, 0.0]
        det1 = {"handedness": "Right", "confidence": 0.92, "landmarks": raw_lm}

        h1 = tracker._build_hand_data(det1, "Right", (480, 640), timestamp_sec=0.033)
        assert h1 is not None

        raw_lm_fast = raw_lm.copy()
        raw_lm_fast[:, 0] += 0.55
        det2 = {"handedness": "Right", "confidence": 0.88, "landmarks": raw_lm_fast}
        h2 = tracker._build_hand_data(det2, "Right", (480, 640), timestamp_sec=0.066)
        assert h2 is not None

        track = tracker._tracks["Right"]
        assert track.wrist_velocity > 0.80

        h3 = tracker._build_hand_data(None, "Right", (480, 640), timestamp_sec=0.099)
        assert h3 is None, "Tracker hallucinated a frozen/coasted skeleton during fast motion!"
        assert track.is_locked is False

    finally:
        tracker.close()


def test_rtmpose_lazy_loading_not_triggered_by_tasks() -> None:
    """Verifies SignHandTracker(preferred_backend='tasks') does NOT eagerly load RTMPoseBackend."""
    t0 = time.perf_counter()
    with SignHandTracker(preferred_backend="tasks") as tracker:
        elapsed = time.perf_counter() - t0
        assert tracker.active_backend_name == "tasks"
        assert tracker._rtmpose_backend is None
        assert tracker._rtmpose_init_attempted is False
        assert elapsed < 5.0, f"Lazy Tasks startup took too long: {elapsed:.2f}s"

        frame = np.full((480, 640, 3), 30, dtype=np.uint8)
        result = tracker.process_frame(frame)
        assert result.active_backend == "tasks"
        assert result.schema_version == SCHEMA_VERSION
        assert result.feature_vector.shape == (182,)


def test_rtmpose_backend_contract_compliance() -> None:
    """Verifies that RTMPose SimCC backend initializes lazily and produces identical 154-D feature contract."""
    from sign_vision.backends import RTMPoseBackend

    backend = RTMPoseBackend()
    if not backend.is_available:
        pytest.skip("RTMPose models not available in environment.")

    try:
        test_frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        tracker = SignHandTracker(preferred_backend="rtmpose")
        assert tracker.active_backend_name == "rtmpose"

        result = tracker.process_frame(test_frame)
        assert isinstance(result, FrameTrackingResult)
        assert result.active_backend == "rtmpose"
        assert result.schema_version == SCHEMA_VERSION
        assert result.feature_vector.shape == (TOTAL_FEATURE_DIM,)
        assert result.feature_vector.dtype == np.float32

        tracker.switch_backend("tasks")
        assert tracker.active_backend_name in ("tasks", "solutions")

        tracker.switch_backend("rtmpose")
        assert tracker.active_backend_name == "rtmpose"

    finally:
        tracker.close()
        backend.close()


def test_camera_read_new_frame_blocks_until_first_frame() -> None:
    """Verifies read_new_frame blocks on timeout when _latest_frame is None instead of busy-spinning."""
    import threading
    from sign_vision.capture import ThreadedCamera

    cam = ThreadedCamera(device_index=0)
    cam._is_running = True

    t0 = time.perf_counter()
    ok, frame, idx, ts = cam.read_new_frame(last_consumed_index=-1, timeout=0.12)
    elapsed = time.perf_counter() - t0
    assert ok is False
    assert frame is None
    assert idx == -1
    assert ts == 0.0
    assert elapsed >= 0.09, f"read_new_frame busy-spun instead of waiting (elapsed={elapsed:.4f}s)"

    def _deliver_frame() -> None:
        time.sleep(0.05)
        with cam._condition:
            cam._latest_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cam._frame_index = 1
            cam._frame_timestamp = 123.456
            cam._condition.notify_all()

    producer = threading.Thread(target=_deliver_frame, daemon=True)
    producer.start()
    ok2, frame2, idx2, ts2 = cam.read_new_frame(last_consumed_index=-1, timeout=0.5)
    producer.join(timeout=1.0)
    cam._is_running = False

    assert ok2 is True
    assert frame2 is not None and frame2.shape == (480, 640, 3)
    assert idx2 == 1
    assert ts2 == pytest.approx(123.456)


def test_image_fallback_cooldown_prevents_consecutive_double_inference() -> None:
    """Verifies IMAGE fallback enforces cooldown and ignores low_confidence when expected hands remain tracked."""
    from types import SimpleNamespace

    tracker = SignHandTracker(
        preferred_backend="tasks",
        enable_image_fallback=True,
        image_fallback_cooldown_frames=5,
    )
    try:
        empty_det = SimpleNamespace(hand_landmarks=[], handedness=[], hand_world_landmarks=[])
        dummy_lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
        low_conf_det = SimpleNamespace(
            hand_landmarks=[dummy_lm],
            handedness=[[SimpleNamespace(category_name="Right", score=0.45)]],
            hand_world_landmarks=[dummy_lm],
        )

        video_calls = 0
        image_calls = 0
        video_return = [low_conf_det]

        class _FakeVideo:
            def detect_for_video(self, mp_img, ts_ms):
                nonlocal video_calls
                video_calls += 1
                return video_return[0]

            def close(self):
                pass

        class _FakeImage:
            def detect(self, mp_img):
                nonlocal image_calls
                image_calls += 1
                return empty_det

            def close(self):
                pass

        tracker._tasks_landmarker_video = _FakeVideo()
        tracker._tasks_landmarker_image = _FakeImage()

        tracker._tracks["Right"].is_locked = True
        tracker._tracks["Right"].coast_count = 0
        tracker._tracks["Right"].wrist_velocity = 0.1

        frame_rgb = np.zeros((480, 640, 3), dtype=np.uint8)

        tracker._frame_count = 1
        tracker._run_detection(frame_rgb, 100, frame_rgb)
        assert image_calls == 0, "Single-frame low_confidence while expected hand is present must not fire IMAGE fallback"

        video_return[0] = empty_det
        for step in range(2, 8):
            tracker._frame_count = step
            tracker._run_detection(frame_rgb, step * 33, frame_rgb)

        assert video_calls == 7
        assert image_calls == 2, f"Expected fallback on frame 2 and frame 7 only (cooldown=5), got {image_calls}"
    finally:
        tracker.close()


