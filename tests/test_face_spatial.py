"""Mathematical invariance, 33-point multi-zone precision, symmetry, and lifecycle tests."""

from __future__ import annotations

import threading
import time
import numpy as np

from sign_vision.engine import SignHandTracker
from sign_vision.face import (
    FACE_MESH_INDICES,
    PRIMARY_ANCHOR_LOCAL_INDICES,
    compute_face_scale,
    compute_hand_face_relation,
)
from sign_vision.schema import (
    FACE_MESH_LANDMARK_COUNT,
    FACE_PRESENCE_IDX,
    LEFT_FACE_END,
    LEFT_FACE_START,
    NMM_END,
    NMM_START,
    RIGHT_FACE_END,
    RIGHT_FACE_START,
    SCHEMA_VERSION,
    TOTAL_FEATURE_DIM,
    FaceContextData,
    FrameTrackingResult,
    SingleHandData,
    build_feature_vector,
)
from sign_vision.transforms import OneEuroFilter, normalize_landmarks
from sign_vision.translation import REST_LABEL, StaticSignClassifier


def _make_face_33(
    nose_xy: tuple[float, float] = (0.50, 0.45),
    scale: float = 0.30,
    image_shape: tuple[int, int] = (480, 640),
    nmm: np.ndarray | None = None,
) -> FaceContextData:
    """Constructs a symmetric 33-point anatomical FaceContextData centered on `nose_xy`."""
    nx, ny = nose_xy
    s = scale
    offsets = np.array(
        [
            [0.00, -0.50, 0.00],
            [-0.18, -0.46, 0.01],
            [+0.18, -0.46, 0.01],
            [-0.34, -0.36, 0.02],
            [+0.34, -0.36, 0.02],
            [0.00, -0.25, 0.00],
            [-0.30, -0.29, 0.01],
            [-0.20, -0.33, 0.00],
            [-0.08, -0.28, 0.00],
            [+0.08, -0.28, 0.00],
            [+0.20, -0.33, 0.00],
            [+0.30, -0.29, 0.01],
            [-0.26, -0.22, 0.01],
            [-0.10, -0.22, 0.00],
            [+0.10, -0.22, 0.00],
            [+0.26, -0.22, 0.01],
            [0.00, -0.13, -0.01],
            [0.00, 0.00, -0.03],
            [-0.08, 0.04, -0.01],
            [+0.08, 0.04, -0.01],
            [0.00, 0.20, -0.01],
            [0.00, 0.24, -0.01],
            [-0.14, 0.22, 0.00],
            [+0.14, 0.22, 0.00],
            [0.00, 0.50, 0.00],
            [-0.14, 0.45, 0.01],
            [+0.14, 0.45, 0.01],
            [-0.31, 0.30, 0.03],
            [+0.31, 0.30, 0.03],
            [-0.38, 0.02, 0.04],
            [+0.38, 0.02, 0.04],
            [-0.24, 0.08, 0.01],
            [+0.24, 0.08, 0.01],
        ],
        dtype=np.float32,
    )
    assert offsets.shape == (FACE_MESH_LANDMARK_COUNT, 3)

    mesh = np.empty_like(offsets)
    mesh[:, 0] = nx + offsets[:, 0] * s
    mesh[:, 1] = ny + offsets[:, 1] * s
    mesh[:, 2] = offsets[:, 2] * s

    h, w = image_shape
    mesh_px = np.empty((FACE_MESH_LANDMARK_COUNT, 2), dtype=np.int32)
    mesh_px[:, 0] = np.clip(np.round(mesh[:, 0] * w), 0, w - 1).astype(np.int32)
    mesh_px[:, 1] = np.clip(np.round(mesh[:, 1] * h), 0, h - 1).astype(np.int32)

    anchors = mesh[list(PRIMARY_ANCHOR_LOCAL_INDICES)].copy()
    pixel_anchors = mesh_px[list(PRIMARY_ANCHOR_LOCAL_INDICES)].copy()
    computed_scale = compute_face_scale(anchors[0, :2], anchors[5, :2])
    markers = (
        np.array([0.30, 0.10, 0.45, 0.05, 0.12, -0.08, 0.04], dtype=np.float32)
        if nmm is None
        else nmm.astype(np.float32)
    )
    return FaceContextData(
        anchors=anchors,
        pixel_anchors=pixel_anchors,
        face_scale=computed_scale,
        non_manual_markers=markers,
        mesh_landmarks=mesh,
        mesh_pixel_landmarks=mesh_px,
    )


def _make_hand(
    handedness: str,
    palm_xy: tuple[float, float],
    index_xy: tuple[float, float],
    image_shape: tuple[int, int] = (480, 640),
) -> SingleHandData:
    pts = np.zeros((21, 3), dtype=np.float32)
    px0, py0 = palm_xy
    ix0, iy0 = index_xy
    pts[:, 0] = px0
    pts[:, 1] = py0 + 0.06
    pts[9, :2] = [px0, py0]
    pts[8, :2] = [ix0, iy0]
    pts[4, :2] = [px0 - 0.02, py0 + 0.01]
    pts[12, :2] = [px0 + 0.01, py0 - 0.04]

    h, w = image_shape
    pixel_pts = np.empty((21, 2), dtype=np.int32)
    pixel_pts[:, 0] = np.clip(np.round(pts[:, 0] * w), 0, w - 1).astype(np.int32)
    pixel_pts[:, 1] = np.clip(np.round(pts[:, 1] * h), 0, h - 1).astype(np.int32)

    return SingleHandData(
        handedness=handedness,  # type: ignore[arg-type]
        confidence=0.95,
        raw_landmarks=pts,
        pixel_landmarks=pixel_pts,
        normalized_landmarks=normalize_landmarks(pts),
        bounding_box=(10, 10, 100, 100),
    )


def test_33_point_mesh_structure_and_one_euro_speed() -> None:
    """Verifies exact 33-point mesh shape, zone counts, finite filtering, and <0.2ms OneEuro overhead."""
    assert len(FACE_MESH_INDICES) == 33
    assert len(set(FACE_MESH_INDICES)) == 33

    face = _make_face_33()
    assert face.has_full_mesh is True
    assert face.mesh_landmarks is not None and face.mesh_landmarks.shape == (33, 3)
    assert face.mesh_pixel_landmarks is not None and face.mesh_pixel_landmarks.shape == (33, 2)

    zones = face.zone_landmarks
    assert {k: v.shape[0] for k, v in zones.items()} == {
        "forehead": 5,
        "eyes": 11,
        "nose": 4,
        "mouth": 4,
        "chin": 5,
        "ear": 4,
    }
    assert sum(v.shape[0] for v in zones.values()) == 33

    filt = OneEuroFilter(min_cutoff=1.5, beta=0.05, d_cutoff=1.0)
    rng = np.random.default_rng(7)
    base = face.mesh_landmarks.copy()

    n_iters = 200
    t_sec = 0.0
    t0 = time.perf_counter()
    for _ in range(n_iters):
        t_sec += 1.0 / 30.0
        noisy = base + rng.normal(0.0, 0.002, size=(33, 3)).astype(np.float32)
        smoothed = filt.filter(noisy, t_sec)
        assert smoothed.shape == (33, 3)
        assert np.all(np.isfinite(smoothed))
    mean_ms = ((time.perf_counter() - t0) * 1000.0) / n_iters
    assert mean_ms < 0.20, f"OneEuroFilter on (33, 3) too slow: {mean_ms:.4f}ms"


def test_multipoint_zone_precision_temple_mouth_cheek_jaw() -> None:
    """Verifies touching temple, mouth corner, cheek, and jaw snaps directly to the exact sub-point."""
    img_shape = (480, 640)
    face = _make_face_33(nose_xy=(0.50, 0.45), scale=0.30, image_shape=img_shape)
    assert face.mesh_landmarks is not None and face.mesh_pixel_landmarks is not None

    cases = [
        (3, "forehead", 0, (0.30, 0.30)),
        (22, "mouth", 3, (0.32, 0.60)),
        (31, "ear", 5, (0.28, 0.56)),
        (27, "chin", 4, (0.28, 0.66)),
    ]

    for local_idx, expected_zone, zone_slot, palm_xy in cases:
        target_xy = (float(face.mesh_landmarks[local_idx, 0]), float(face.mesh_landmarks[local_idx, 1]))
        target_px = (int(face.mesh_pixel_landmarks[local_idx, 0]), int(face.mesh_pixel_landmarks[local_idx, 1]))

        hand = _make_hand("Right", palm_xy=palm_xy, index_xy=target_xy, image_shape=img_shape)
        rel = compute_hand_face_relation(hand, face, img_shape)
        assert rel.closest_zone == expected_zone, f"local={local_idx}: got {rel.closest_zone}, expected {expected_zone}"
        assert rel.zone_distances[zone_slot] < 1e-4
        assert rel.closest_face_point_px == target_px


def test_hand_face_translation_and_scale_invariance() -> None:
    """Shifting both 33-pt face & hand by (+0.25, -0.18) and scaling 1.8x around nose preserves all 10 features."""
    img_shape = (480, 640)
    face_base = _make_face_33(nose_xy=(0.45, 0.55), scale=0.25, image_shape=img_shape)
    hand_base = _make_hand("Right", palm_xy=(0.55, 0.58), index_xy=(0.52, 0.49), image_shape=img_shape)

    rel_base = compute_hand_face_relation(hand_base, face_base, img_shape)
    feat_base = rel_base.to_feature_block()

    shift = np.array([0.25, -0.18, 0.0], dtype=np.float32)
    scale_factor = 1.8
    nose_origin = face_base.nose.copy()

    assert face_base.mesh_landmarks is not None
    tr_mesh = ((face_base.mesh_landmarks - nose_origin) * scale_factor) + nose_origin + shift
    h, w = img_shape
    tr_mesh_px = np.empty((FACE_MESH_LANDMARK_COUNT, 2), dtype=np.int32)
    tr_mesh_px[:, 0] = np.clip(np.round(tr_mesh[:, 0] * w), 0, w - 1).astype(np.int32)
    tr_mesh_px[:, 1] = np.clip(np.round(tr_mesh[:, 1] * h), 0, h - 1).astype(np.int32)
    tr_anchors = tr_mesh[list(PRIMARY_ANCHOR_LOCAL_INDICES)].copy()
    tr_px = tr_mesh_px[list(PRIMARY_ANCHOR_LOCAL_INDICES)].copy()

    face_tr = FaceContextData(
        anchors=tr_anchors,
        pixel_anchors=tr_px,
        face_scale=compute_face_scale(tr_anchors[0, :2], tr_anchors[5, :2]),
        non_manual_markers=face_base.non_manual_markers.copy(),
        mesh_landmarks=tr_mesh,
        mesh_pixel_landmarks=tr_mesh_px,
    )

    tr_hand_raw = ((hand_base.raw_landmarks - nose_origin) * scale_factor) + nose_origin + shift
    tr_hand_px = np.empty((21, 2), dtype=np.int32)
    tr_hand_px[:, 0] = np.clip(np.round(tr_hand_raw[:, 0] * w), 0, w - 1).astype(np.int32)
    tr_hand_px[:, 1] = np.clip(np.round(tr_hand_raw[:, 1] * h), 0, h - 1).astype(np.int32)
    hand_tr = SingleHandData(
        handedness="Right",
        confidence=0.95,
        raw_landmarks=tr_hand_raw,
        pixel_landmarks=tr_hand_px,
        normalized_landmarks=normalize_landmarks(tr_hand_raw),
        bounding_box=(10, 10, 100, 100),
    )

    rel_tr = compute_hand_face_relation(hand_tr, face_tr, img_shape)
    feat_tr = rel_tr.to_feature_block()

    np.testing.assert_allclose(feat_tr, feat_base, atol=1e-5)
    assert rel_tr.closest_zone == rel_base.closest_zone


def test_left_right_hand_face_symmetry() -> None:
    """Mirrored Left and Right hands at equal offsets yield identical 33-pt zone distances and mirrored dx signs."""
    img_shape = (480, 640)
    face = _make_face_33(nose_xy=(0.50, 0.45), scale=0.30, image_shape=img_shape)

    right_raw = np.zeros((21, 3), dtype=np.float32)
    right_raw[:, :2] = [0.60, 0.35]
    right_raw[9, :2] = [0.58, 0.38]
    right_raw[8, :2] = [0.54, 0.31]
    right_raw[4, :2] = [0.56, 0.39]
    right_raw[12, :2] = [0.59, 0.33]

    left_raw = right_raw.copy()
    left_raw[:, 0] = 1.0 - right_raw[:, 0]

    h, w = img_shape

    def _build(side: str, raw: np.ndarray) -> SingleHandData:
        px = np.empty((21, 2), dtype=np.int32)
        px[:, 0] = np.clip(np.round(raw[:, 0] * w), 0, w - 1).astype(np.int32)
        px[:, 1] = np.clip(np.round(raw[:, 1] * h), 0, h - 1).astype(np.int32)
        return SingleHandData(
            handedness=side,  # type: ignore[arg-type]
            confidence=0.95,
            raw_landmarks=raw,
            pixel_landmarks=px,
            normalized_landmarks=normalize_landmarks(raw),
            bounding_box=(10, 10, 100, 100),
        )

    left_hand = _build("Left", left_raw)
    right_hand = _build("Right", right_raw)

    rel_l = compute_hand_face_relation(left_hand, face, img_shape)
    rel_r = compute_hand_face_relation(right_hand, face, img_shape)

    vec = build_feature_vector(
        left_hand,
        right_hand,
        face=face,
        left_face_relation=rel_l,
        right_face_relation=rel_r,
    )
    assert vec.shape == (182,)
    assert vec[FACE_PRESENCE_IDX] == 1.0

    l_block = vec[LEFT_FACE_START:LEFT_FACE_END]
    r_block = vec[RIGHT_FACE_START:RIGHT_FACE_END]

    assert np.isclose(l_block[0], -r_block[0], atol=1e-5)
    assert np.isclose(l_block[1], r_block[1], atol=1e-5)
    assert np.isclose(l_block[2], -r_block[2], atol=1e-5)
    assert np.isclose(l_block[3], r_block[3], atol=1e-5)
    np.testing.assert_allclose(l_block[4:10], r_block[4:10], atol=1e-5)
    np.testing.assert_allclose(vec[NMM_START:NMM_END], face.non_manual_markers, atol=1e-6)


def test_zone_localization_chin_forehead_and_away() -> None:
    """Verifies exact zone classification for chin, forehead, and distant hand positions."""
    img_shape = (480, 640)
    face = _make_face_33(nose_xy=(0.50, 0.45), scale=0.30, image_shape=img_shape)

    chin_xy = (float(face.chin[0]), float(face.chin[1]))
    hand_chin = _make_hand("Right", palm_xy=(chin_xy[0] + 0.04, chin_xy[1] + 0.06), index_xy=chin_xy)
    rel_chin = compute_hand_face_relation(hand_chin, face, img_shape)
    assert rel_chin.closest_zone == "chin"
    assert rel_chin.zone_distances[4] < 1e-4

    forehead_xy = (float(face.forehead[0]), float(face.forehead[1]))
    hand_fh = _make_hand("Left", palm_xy=(forehead_xy[0] - 0.04, forehead_xy[1] + 0.05), index_xy=forehead_xy)
    rel_fh = compute_hand_face_relation(hand_fh, face, img_shape)
    assert rel_fh.closest_zone == "forehead"
    assert rel_fh.zone_distances[0] < 1e-4

    hand_far = _make_hand("Right", palm_xy=(0.95, 0.95), index_xy=(0.94, 0.92))
    rel_far = compute_hand_face_relation(hand_far, face, img_shape)
    assert rel_far.closest_zone == "away"
    assert rel_far.closest_distance > 0.50


def test_no_face_graceful_padding_and_zero_hand_rest_guard() -> None:
    """Verifies zero-padding when face=None and _REST_ fast-path when hands are absent despite has_face=1."""
    assert TOTAL_FEATURE_DIM == 182
    assert SCHEMA_VERSION == "v4_182"

    hand = _make_hand("Right", palm_xy=(0.55, 0.55), index_xy=(0.53, 0.48))
    vec_no_face = build_feature_vector(None, hand, face=None)
    assert vec_no_face.shape == (182,)
    assert vec_no_face.dtype == np.float32
    assert vec_no_face[FACE_PRESENCE_IDX] == 0.0
    np.testing.assert_allclose(vec_no_face[155:182], 0.0)
    assert np.all(np.isfinite(vec_no_face))

    rng = np.random.default_rng(11)
    X_rows, y_rows = [], []
    for idx, lbl in enumerate(["HELLO", "YES", REST_LABEL]):
        for _ in range(15):
            v = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
            v[1] = 1.0
            v[78:154] = rng.normal(idx * 0.6, 0.05, size=76).astype(np.float32)
            v[154] = 1.0
            v[175:182] = rng.uniform(0.0, 0.5, size=7).astype(np.float32)
            X_rows.append(v)
            y_rows.append(lbl)

    clf = StaticSignClassifier()
    clf.fit(np.stack(X_rows), y_rows, model_type="rf", trained_backend="tasks")

    face_only_vec = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
    face_only_vec[154] = 1.0
    face_only_vec[175:182] = np.array([0.8, 0.1, 0.6, 0.2, 0.3, -0.2, 0.1], dtype=np.float32)

    pred = clf.predict_frame(face_only_vec)
    assert pred.label == REST_LABEL
    assert pred.is_rest is True
    assert pred.confidence == 1.0
    assert pred.inference_latency_ms == 0.0


def test_parallel_and_disabled_face_lifecycle_and_wireframe_draw() -> None:
    """Verifies SignHandTracker parallel/disabled face lifecycle and 33-point wireframe drawing."""
    frame = np.full((480, 640, 3), 35, dtype=np.uint8)

    with SignHandTracker(
        max_num_hands=1,
        enable_face_tracking=False,
        preferred_backend="tasks",
    ) as tracker_off:
        assert tracker_off._face_tracker is None
        assert tracker_off._face_executor is None
        res_off = tracker_off.process_frame(frame, timestamp_ms=100.0)
        assert res_off.feature_vector.shape == (182,)
        assert res_off.face is None
        assert res_off.feature_vector[FACE_PRESENCE_IDX] == 0.0

        synth_face = _make_face_33()
        synth_hand = _make_hand("Right", palm_xy=(0.45, 0.55), index_xy=(float(synth_face.mesh_landmarks[22, 0]), float(synth_face.mesh_landmarks[22, 1])))
        rel = compute_hand_face_relation(synth_hand, synth_face, (480, 640))
        synth_res = FrameTrackingResult(
            frame_index=2,
            timestamp_ms=133.0,
            inference_latency_ms=10.0,
            left_hand=None,
            right_hand=synth_hand,
            presence_mask=(0, 1),
            feature_vector=build_feature_vector(None, synth_hand, face=synth_face, right_face_relation=rel),
            face=synth_face,
            right_face_relation=rel,
        )
        drawn = tracker_off.draw_overlays(frame, synth_res, show_face=True)
        assert drawn.shape == frame.shape
        assert not np.array_equal(drawn, frame)

    threads_before = {t.name for t in threading.enumerate()}
    with SignHandTracker(
        max_num_hands=1,
        enable_face_tracking=True,
        parallel_face_inference=True,
        preferred_backend="tasks",
    ) as tracker_on:
        assert tracker_on._face_tracker is not None
        assert tracker_on._face_tracker.is_available is True
        assert tracker_on._face_executor is not None
        for i in range(3):
            res_on = tracker_on.process_frame(frame, timestamp_ms=(i + 1) * 33.0)
            assert res_on.feature_vector.shape == (182,)
            assert res_on.schema_version == "v4_182"
            assert np.all(np.isfinite(res_on.feature_vector))
            ann = tracker_on.draw_overlays(frame, res_on, show_face=True)
            assert ann.shape == frame.shape

    assert tracker_on._face_executor is None
    assert tracker_on._face_tracker is None
    leaked = [t.name for t in threading.enumerate() if t.name.startswith("SignVisionFace") and t.name not in threads_before]
    assert not leaked, f"Leaked face worker threads after close(): {leaked}"
