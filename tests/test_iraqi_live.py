"""Unit tests for IraqiSignRecognizer."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from sign_vision.schema import (
    FACE_ANCHOR_COUNT,
    FACE_ZONE_COUNT,
    NON_MANUAL_MARKER_DIM,
    SCHEMA_VERSION,
    TOTAL_FEATURE_DIM,
    FaceContextData,
    FrameTrackingResult,
    HandFaceRelation,
    SingleHandData,
)
from sign_vision.translation.iraqi_live import IraqiSignRecognizer


def _make_face(head_roll: float = 0.0, face_scale: float = 0.26) -> FaceContextData:
    anchors = np.array(
        [
            [0.50, 0.16, 0.0],
            [0.50, 0.24, 0.0],
            [0.50, 0.30, 0.0],
            [0.50, 0.35, 0.0],
            [0.50, 0.37, 0.0],
            [0.50, 0.42, 0.0],
            [0.40, 0.30, 0.0],
            [0.60, 0.30, 0.0],
        ],
        dtype=np.float32,
    )
    px = np.zeros((FACE_ANCHOR_COUNT, 2), dtype=np.int32)
    nmm = np.zeros(NON_MANUAL_MARKER_DIM, dtype=np.float32)
    nmm[6] = head_roll
    return FaceContextData(anchors=anchors, pixel_anchors=px, face_scale=face_scale, non_manual_markers=nmm)


def _make_world_skeleton(straight: bool = True) -> np.ndarray:
    """Builds a realistic 3D metric hand skeleton (straight open fingers vs folded fist)."""
    w = np.zeros((21, 3), dtype=np.float32)
    chains = (
        (1, 2, 3, 4, -0.04),
        (5, 6, 7, 8, -0.02),
        (9, 10, 11, 12, 0.00),
        (13, 14, 15, 16, 0.02),
        (17, 18, 19, 20, 0.04),
    )
    for mcp, pip, dip, tip, x_off in chains:
        w[mcp] = [x_off, -0.05, 0.0]
        w[pip] = [x_off, -0.08, 0.0]
        if straight or mcp == 1:
            w[dip] = [x_off, -0.10, 0.0]
            w[tip] = [x_off, -0.12, 0.0]
        else:
            # Folded back toward palm/wrist (fist)
            w[dip] = [x_off, -0.07, -0.015]
            w[tip] = [x_off, -0.045, -0.01]
    return w


def _make_hand(
    side: str,
    wrist_xy: tuple[float, float],
    tip_offset: tuple[float, float] = (0.0, -0.14),
    curls: tuple[float, float, float, float, float] = (0.9, 0.9, 0.9, 0.9, 0.9),
    pinches: tuple[float, float, float, float] = (0.65, 0.72, 0.80, 0.88),
    tilt_deg: float = 0.0,
    mask: int = 31,
    world_straight: bool | None = None,
) -> SingleHandData:
    raw = np.zeros((21, 3), dtype=np.float32)
    wx, wy = wrist_xy
    dx, dy = tip_offset
    for i in range(21):
        frac = 0.0 if i == 0 else (0.5 if i in (1, 5, 9, 13, 17) else 1.0)
        raw[i, 0] = wx + dx * frac
        raw[i, 1] = wy + dy * frac
    px = np.zeros((21, 2), dtype=np.int32)
    world = _make_world_skeleton(world_straight) if world_straight is not None else np.zeros((21, 3), dtype=np.float32)
    return SingleHandData(
        handedness=side,  # type: ignore[arg-type]
        confidence=0.95,
        raw_landmarks=raw,
        pixel_landmarks=px,
        normalized_landmarks=np.zeros((21, 3), dtype=np.float32),
        bounding_box=(100, 100, 200, 220),
        world_landmarks=world,
        finger_curls=np.array(curls, dtype=np.float32),
        pinch_distances=np.array(pinches, dtype=np.float32),
        binary_mask=mask,
        tilt_angle_deg=tilt_deg,
    )


def _make_rel(
    side: str,
    zone_dists: tuple[float, float, float, float, float, float],
    closest_zone: str = "away",
) -> HandFaceRelation:
    zd = np.array(zone_dists, dtype=np.float32)
    assert zd.shape == (FACE_ZONE_COUNT,)
    return HandFaceRelation(
        handedness=side,  # type: ignore[arg-type]
        palm_rel_xy=np.zeros(2, dtype=np.float32),
        index_rel_xy=np.zeros(2, dtype=np.float32),
        zone_distances=zd,
        closest_zone=closest_zone,  # type: ignore[arg-type]
        closest_distance=float(np.min(zd)),
        closest_hand_point_px=(150, 150),
        closest_face_point_px=(320, 180),
    )


def _frame(
    idx: int,
    *,
    left: SingleHandData | None = None,
    right: SingleHandData | None = None,
    face: FaceContextData | None = None,
    l_rel: HandFaceRelation | None = None,
    r_rel: HandFaceRelation | None = None,
) -> FrameTrackingResult:
    return FrameTrackingResult(
        frame_index=idx,
        timestamp_ms=float(idx * 33.0),
        inference_latency_ms=4.0,
        left_hand=left,
        right_hand=right,
        presence_mask=(1 if left else 0, 1 if right else 0),
        feature_vector=np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32),
        active_backend="tasks",
        schema_version=SCHEMA_VERSION,
        face=face,
        left_face_relation=l_rel,
        right_face_relation=r_rel,
    )


def test_recognizes_stop_and_hello_with_foreshortening_and_passive_other_hand() -> None:
    rec = IraqiSignRecognizer(confirm_frames=3)
    face = _make_face(face_scale=0.42)
    close_shoulder = _make_rel("Right", (0.65, 0.56, 0.47, 0.32, 0.14, 0.38), "chin")
    passive_left = _make_hand("Left", (0.25, 0.90), curls=(0.2, 0.2, 0.2, 0.2, 0.2), mask=0)
    far_left = _make_rel("Left", (2.2, 2.0, 1.9, 1.8, 1.6, 1.8), "away")

    for i in range(1, 8):
        rh = _make_hand(
            "Right",
            (0.72, 0.42),
            curls=(0.92, 0.44, 0.46, 0.43, 0.48),
            pinches=(0.71, 0.85, 0.97, 1.08),
            tilt_deg=7.0,
            mask=15,
            world_straight=True,
        )
        st = rec.update(_frame(i, left=passive_left, right=rh, face=face, l_rel=far_left, r_rel=close_shoulder))
    assert st.active_sign == "STOP"

    rec.reset()
    xs = [0.60, 0.68, 0.77, 0.70, 0.61, 0.71, 0.79, 0.69]
    for i, x in enumerate(xs, start=1):
        rh = _make_hand(
            "Right",
            (x, 0.46),
            curls=(0.90, 0.46, 0.48, 0.44, 0.47),
            pinches=(0.55, 0.65, 0.70, 0.75),
            tilt_deg=-82.0,
            mask=31,
            world_straight=True,
        )
        st = rec.update(_frame(i, left=passive_left, right=rh, face=face, l_rel=far_left, r_rel=close_shoulder))
    assert st.active_sign == "HELLO"


def test_recognizes_face_anchored_signs_water_food_heat_sleep() -> None:
    face = _make_face()

    rec = IraqiSignRecognizer(confirm_frames=3)
    rel_chin = _make_rel("Right", (0.41, 0.27, 0.37, 0.30, 0.12, 0.18), "chin")
    for i in range(1, 8):
        rh = _make_hand("Right", (0.56, 0.44), curls=(0.96, 0.77, 0.21, 0.0, 0.10), pinches=(0.45, 0.32, 0.43, 0.47), mask=24)
        st = rec.update(_frame(i, right=rh, face=face, r_rel=rel_chin))
    assert st.active_sign == "WATER"

    rec.reset()
    rel_mouth = _make_rel("Right", (0.59, 0.38, 0.24, 0.12, 0.07, 0.20), "chin")
    for i in range(1, 8):
        rh = _make_hand("Right", (0.52, 0.42), curls=(0.95, 0.48, 0.50, 0.52, 0.69), pinches=(0.29, 0.32, 0.31, 0.26), mask=31)
        st = rec.update(_frame(i, right=rh, face=face, r_rel=rel_mouth))
    assert st.active_sign == "FOOD"

    rec.reset()
    rel_fh = _make_rel("Right", (0.12, 0.24, 0.45, 0.75, 0.90, 0.58), "forehead")
    for i in range(1, 8):
        rh = _make_hand("Right", (0.50, 0.18), curls=(0.90, 0.75, 0.72, 0.68, 0.70), tilt_deg=78.0, mask=31)
        st = rec.update(_frame(i, right=rh, face=face, r_rel=rel_fh))
    assert st.active_sign == "HEAT"

    rec.reset()
    tilted_face = _make_face(head_roll=0.35)
    rel_jaw = _make_rel("Right", (0.55, 0.40, 0.42, 0.36, 0.14, 0.22), "chin")
    for i in range(1, 8):
        rh = _make_hand("Right", (0.60, 0.36), curls=(0.95, 0.90, 0.92, 0.92, 0.90), mask=31)
        st = rec.update(_frame(i, right=rh, face=tilted_face, r_rel=rel_jaw))
    assert st.active_sign == "SLEEP"


def test_standing_and_sitting_survive_preparation_motion_and_card_poses() -> None:
    face = _make_face(face_scale=0.44)
    far_l = _make_rel("Left", (1.6, 1.5, 1.4, 1.3, 1.2, 1.3), "away")
    far_r = _make_rel("Right", (1.6, 1.5, 1.4, 1.3, 1.2, 1.3), "away")

    # Raise hands first, then push downward for SITTING
    rec = IraqiSignRecognizer(confirm_frames=3)
    ys_sit = [0.78, 0.68, 0.58, 0.50, 0.54, 0.59, 0.64, 0.69, 0.73]
    for i, y in enumerate(ys_sit, start=1):
        lh = _make_hand("Left", (0.36, y), curls=(0.6, 0.25, 0.22, 0.20, 0.20), mask=0, world_straight=False)
        rh = _make_hand("Right", (0.64, y), curls=(0.6, 0.25, 0.22, 0.20, 0.20), mask=0, world_straight=False)
        st = rec.update(_frame(i, left=lh, right=rh, face=face, l_rel=far_l, r_rel=far_r))
    assert st.active_sign == "SITTING"

    # Lower hands first, then raise upward for STANDING
    rec.reset()
    ys_stand = [0.52, 0.64, 0.76, 0.71, 0.65, 0.59, 0.53, 0.49]
    for i, y in enumerate(ys_stand, start=1):
        lh = _make_hand("Left", (0.36, y), curls=(0.85, 0.50, 0.52, 0.48, 0.50), mask=31, world_straight=True)
        rh = _make_hand("Right", (0.64, y), curls=(0.85, 0.50, 0.52, 0.48, 0.50), mask=31, world_straight=True)
        st = rec.update(_frame(i, left=lh, right=rh, face=face, l_rel=far_l, r_rel=far_r))
    assert st.active_sign == "STANDING"


def test_close_webcam_two_hand_signs_help_bathroom_cold_thank_you() -> None:
    face = _make_face(face_scale=0.46)
    far_l = _make_rel("Left", (1.5, 1.4, 1.3, 1.2, 1.1, 1.2), "away")
    far_r = _make_rel("Right", (1.5, 1.4, 1.3, 1.2, 1.1, 1.2), "away")

    rec = IraqiSignRecognizer(confirm_frames=3)
    for i in range(1, 8):
        lh = _make_hand("Left", (0.38, 0.74), tip_offset=(0.20, 0.0), curls=(0.95, 0.85, 0.76, 0.66, 0.69), tilt_deg=85.0, mask=31)
        rh = _make_hand("Right", (0.48, 0.58), tip_offset=(-0.05, -0.10), curls=(0.88, 0.05, 0.02, 0.02, 0.02), tilt_deg=70.0, mask=16)
        st = rec.update(_frame(i, left=lh, right=rh, face=face, l_rel=far_l, r_rel=far_r))
    assert st.active_sign == "HELP"

    rec.reset()
    for i in range(1, 8):
        lh = _make_hand("Left", (0.41, 0.64), tip_offset=(0.06, -0.08), curls=(0.75, 0.12, 0.10, 0.10, 0.10), mask=16)
        rh = _make_hand("Right", (0.59, 0.64), tip_offset=(-0.06, -0.08), curls=(0.75, 0.12, 0.10, 0.10, 0.10), mask=16)
        st = rec.update(_frame(i, left=lh, right=rh, face=face, l_rel=far_l, r_rel=far_r))
    assert st.active_sign == "BATHROOM"

    rec.reset()
    for i in range(1, 8):
        lh = _make_hand("Left", (0.38, 0.62), tip_offset=(-0.06, -0.15), curls=(0.4, 0.1, 0.1, 0.1, 0.1), mask=0)
        rh = _make_hand("Right", (0.62, 0.62), tip_offset=(+0.06, -0.15), curls=(0.4, 0.1, 0.1, 0.1, 0.1), mask=0)
        st = rec.update(_frame(i, left=lh, right=rh, face=face, l_rel=far_l, r_rel=far_r))
    assert st.active_sign == "COLD"

    rec.reset()
    for i in range(1, 9):
        spread = i * 0.025
        drop = i * 0.020
        d_ch = 0.25 + i * 0.11
        rel_l = _make_rel("Left", (1.2, 0.95, 0.75, d_ch + 0.1, d_ch, 0.80), "chin")
        rel_r = _make_rel("Right", (1.2, 0.95, 0.75, d_ch + 0.1, d_ch, 0.80), "chin")
        lh = _make_hand("Left", (0.45 - spread, 0.48 + drop), curls=(0.88, 0.88, 0.88, 0.86, 0.84), mask=31)
        rh = _make_hand("Right", (0.55 + spread, 0.48 + drop), curls=(0.88, 0.88, 0.88, 0.86, 0.84), mask=31)
        st = rec.update(_frame(i, left=lh, right=rh, face=face, l_rel=rel_l, r_rel=rel_r))
    assert st.active_sign == "THANK_YOU"


def test_personal_few_shot_prototype_teaching_and_persistence(tmp_path: Path) -> None:
    proto_file = tmp_path / "personal_templates.npz"
    rec = IraqiSignRecognizer(confirm_frames=3, prototypes_path=proto_file)
    face = _make_face()
    far = _make_rel("Right", (1.6, 1.5, 1.4, 1.3, 1.2, 1.3), "away")

    for i in range(1, 8):
        custom_rh = _make_hand("Right", (0.62, 0.60), curls=(0.30, 0.75, 0.75, 0.15, 0.15), pinches=(0.6, 0.6, 0.6, 0.6), mask=12)
        st = rec.update(_frame(i, right=custom_rh, face=face, r_rel=far))
    assert st.active_sign is None

    assert rec.register_personal_prototype("BATHROOM") is True
    assert proto_file.exists()

    rec2 = IraqiSignRecognizer(confirm_frames=3, prototypes_path=proto_file)
    assert rec2.prototype_counts == {"BATHROOM": 1}
    for i in range(1, 7):
        custom_rh = _make_hand("Right", (0.62, 0.60), curls=(0.30, 0.75, 0.75, 0.15, 0.15), pinches=(0.6, 0.6, 0.6, 0.6), mask=12)
        st2 = rec2.update(_frame(i, right=custom_rh, face=face, r_rel=far))
    assert st2.active_sign == "BATHROOM"
