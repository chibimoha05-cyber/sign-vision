"""Selective 66-point anatomical face mesh, non-manual markers, and proximity-gated spatial relations.

Extracts 66 verified anatomical facial landmarks (grouped into 6 canonical zones) and
7 compact grammatical non-manual markers from MediaPipe FaceLandmarker without exposing
identity-specific raw 478-point meshes, and computes scale- and translation-invariant
multi-point hand-to-face proximity features with explicit contact / near / away gating.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Literal, Optional, Tuple
import urllib.request
import cv2
import numpy as np

from sign_vision.schema import (
    FACE_MESH_LANDMARK_COUNT,
    FACE_ZONE_NAMES,
    FACE_ZONE_SLICES,
    FaceContextData,
    FaceZoneLiteral,
    HandFaceRelation,
    ProximityTierLiteral,
    SingleHandData,
)
from sign_vision.transforms import OneEuroFilter

logger = logging.getLogger(__name__)

FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)

# Forehead (10 pts, indices 0..9)
LM_FOREHEAD = 10
LM_FOREHEAD_MID = 151
LM_FOREHEAD_INNER_RIGHT = 109
LM_FOREHEAD_INNER_LEFT = 338
LM_FOREHEAD_RIGHT = 67
LM_FOREHEAD_LEFT = 297
LM_FOREHEAD_OUTER_RIGHT = 103
LM_FOREHEAD_OUTER_LEFT = 332
LM_TEMPLE_RIGHT = 54
LM_TEMPLE_LEFT = 284

# Eyes & Brows (22 pts, indices 10..31)
LM_EYES_CENTER = 168
LM_BROW_CENTER = 9
LM_RIGHT_BROW_OUTER = 70
LM_RIGHT_BROW_OUTER_ARCH = 63
LM_RIGHT_BROW_ARCH = 105
LM_RIGHT_BROW_INNER_ARCH = 66
LM_RIGHT_BROW_INNER = 107
LM_LEFT_BROW_OUTER = 300
LM_LEFT_BROW_OUTER_ARCH = 293
LM_LEFT_BROW_ARCH = 334
LM_LEFT_BROW_INNER_ARCH = 296
LM_LEFT_BROW_INNER = 336
LM_RIGHT_EYE_OUTER = 33
LM_RIGHT_EYE_UPPER = 159
LM_RIGHT_EYE_INNER = 133
LM_RIGHT_EYE_LOWER = 145
LM_RIGHT_BROW_LOWER = 46
LM_LEFT_EYE_OUTER = 263
LM_LEFT_EYE_UPPER = 386
LM_LEFT_EYE_INNER = 362
LM_LEFT_EYE_LOWER = 374
LM_LEFT_BROW_LOWER = 276

# Nose (8 pts, indices 32..39)
LM_NOSE_BRIDGE = 6
LM_NOSE_DORSUM = 197
LM_NOSE = 1
LM_NOSE_BASE = 2
LM_NOSE_ALAR_RIGHT = 98
LM_NOSE_ALAR_LEFT = 327
LM_NOSE_WING_RIGHT = 48
LM_NOSE_WING_LEFT = 278

# Mouth (8 pts, indices 40..47)
LM_MOUTH_UPPER = 13
LM_MOUTH_LOWER = 14
LM_MOUTH_CORNER_RIGHT = 61
LM_MOUTH_CORNER_LEFT = 291
LM_MOUTH_UPPER_RIGHT = 37
LM_MOUTH_UPPER_LEFT = 267
LM_MOUTH_LOWER_RIGHT = 84
LM_MOUTH_LOWER_LEFT = 314

# Chin & Jawline (10 pts, indices 48..57)
LM_CHIN = 152
LM_CHIN_FRONT = 199
LM_CHIN_FLANK_RIGHT = 148
LM_CHIN_FLANK_LEFT = 377
LM_JAW_LOWER_RIGHT = 150
LM_JAW_LOWER_LEFT = 379
LM_JAW_MID_RIGHT = 136
LM_JAW_MID_LEFT = 365
LM_JAW_ANGLE_RIGHT = 172
LM_JAW_ANGLE_LEFT = 397

# Ears & Cheeks (8 pts, indices 58..65)
LM_RIGHT_EAR_CHEEK = 234
LM_LEFT_EAR_CHEEK = 454
LM_RIGHT_EAR_UPPER = 127
LM_LEFT_EAR_UPPER = 356
LM_CHEEK_MID_RIGHT = 50
LM_CHEEK_MID_LEFT = 280
LM_CHEEK_OUTER_RIGHT = 123
LM_CHEEK_OUTER_LEFT = 352

FACE_MESH_INDICES: Tuple[int, ...] = (
    # Forehead (0..9)
    LM_FOREHEAD,
    LM_FOREHEAD_MID,
    LM_FOREHEAD_INNER_RIGHT,
    LM_FOREHEAD_INNER_LEFT,
    LM_FOREHEAD_RIGHT,
    LM_FOREHEAD_LEFT,
    LM_FOREHEAD_OUTER_RIGHT,
    LM_FOREHEAD_OUTER_LEFT,
    LM_TEMPLE_RIGHT,
    LM_TEMPLE_LEFT,
    # Eyes & Brows (10..31)
    LM_EYES_CENTER,
    LM_BROW_CENTER,
    LM_RIGHT_BROW_OUTER,
    LM_RIGHT_BROW_OUTER_ARCH,
    LM_RIGHT_BROW_ARCH,
    LM_RIGHT_BROW_INNER_ARCH,
    LM_RIGHT_BROW_INNER,
    LM_LEFT_BROW_OUTER,
    LM_LEFT_BROW_OUTER_ARCH,
    LM_LEFT_BROW_ARCH,
    LM_LEFT_BROW_INNER_ARCH,
    LM_LEFT_BROW_INNER,
    LM_RIGHT_EYE_OUTER,
    LM_RIGHT_EYE_UPPER,
    LM_RIGHT_EYE_INNER,
    LM_RIGHT_EYE_LOWER,
    LM_RIGHT_BROW_LOWER,
    LM_LEFT_EYE_OUTER,
    LM_LEFT_EYE_UPPER,
    LM_LEFT_EYE_INNER,
    LM_LEFT_EYE_LOWER,
    LM_LEFT_BROW_LOWER,
    # Nose (32..39)
    LM_NOSE_BRIDGE,
    LM_NOSE_DORSUM,
    LM_NOSE,
    LM_NOSE_BASE,
    LM_NOSE_ALAR_RIGHT,
    LM_NOSE_ALAR_LEFT,
    LM_NOSE_WING_RIGHT,
    LM_NOSE_WING_LEFT,
    # Mouth (40..47)
    LM_MOUTH_UPPER,
    LM_MOUTH_LOWER,
    LM_MOUTH_CORNER_RIGHT,
    LM_MOUTH_CORNER_LEFT,
    LM_MOUTH_UPPER_RIGHT,
    LM_MOUTH_UPPER_LEFT,
    LM_MOUTH_LOWER_RIGHT,
    LM_MOUTH_LOWER_LEFT,
    # Chin & Jawline (48..57)
    LM_CHIN,
    LM_CHIN_FRONT,
    LM_CHIN_FLANK_RIGHT,
    LM_CHIN_FLANK_LEFT,
    LM_JAW_LOWER_RIGHT,
    LM_JAW_LOWER_LEFT,
    LM_JAW_MID_RIGHT,
    LM_JAW_MID_LEFT,
    LM_JAW_ANGLE_RIGHT,
    LM_JAW_ANGLE_LEFT,
    # Ears & Cheeks (58..65)
    LM_RIGHT_EAR_CHEEK,
    LM_LEFT_EAR_CHEEK,
    LM_RIGHT_EAR_UPPER,
    LM_LEFT_EAR_UPPER,
    LM_CHEEK_MID_RIGHT,
    LM_CHEEK_MID_LEFT,
    LM_CHEEK_OUTER_RIGHT,
    LM_CHEEK_OUTER_LEFT,
)

# Local indices of the 8 primary anchors inside the 66-point mesh:
# (forehead=10, eyes_center=168, nose=1, mouth_upper=13, mouth_lower=14, chin=152, right_ear=234, left_ear=454)
PRIMARY_ANCHOR_LOCAL_INDICES: Tuple[int, ...] = (0, 10, 34, 40, 41, 48, 58, 59)
ANCHOR_INDICES: Tuple[int, ...] = tuple(FACE_MESH_INDICES[i] for i in PRIMARY_ANCHOR_LOCAL_INDICES)

FACE_ZONE_MEDIAPIPE_IDS: Dict[str, Tuple[int, ...]] = {
    zone: tuple(FACE_MESH_INDICES[sl]) for zone, sl in FACE_ZONE_SLICES.items()
}

FACE_WIREFRAME_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Forehead hairline arc
    (8, 6), (6, 4), (4, 2), (2, 0), (0, 3), (3, 5), (5, 7), (7, 9),
    (0, 1), (1, 11),
    # Right & left eyebrows
    (12, 13), (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20), (20, 21),
    # Right & left eye contours
    (22, 23), (23, 24), (24, 25), (25, 22),
    (27, 28), (28, 29), (29, 30), (30, 27),
    # Nose bridge & nostrils
    (10, 32), (32, 33), (33, 34), (34, 35),
    (38, 36), (36, 35), (35, 37), (37, 39),
    # Mouth outer contour
    (42, 44), (44, 40), (40, 45), (45, 43),
    (43, 47), (47, 41), (41, 46), (46, 42),
    # Jawline & ears
    (60, 58), (58, 56), (56, 54), (54, 52), (52, 50), (50, 48),
    (48, 51), (51, 53), (53, 55), (55, 57), (57, 59), (59, 61),
    (48, 49),
)

FACE_KEY_LOCAL_INDICES: frozenset[int] = frozenset(
    {0, 1, 8, 9, 10, 14, 19, 22, 27, 34, 40, 41, 42, 43, 48, 56, 57, 58, 59, 62, 63, 64, 65}
)

HAND_CONTACT_INDICES: Tuple[int, ...] = (4, 8, 12, 16, 20, 9)
HAND_INDEX_TIP = 8
HAND_PALM_CENTER = 9

FACE_SCALE_EPS = 1e-4
CONTACT_THRESHOLD = 0.24
NEAR_THRESHOLD = 0.45
AWAY_THRESHOLD = NEAR_THRESHOLD


def ensure_face_model_asset(target_path: str = "models/face_landmarker.task") -> Optional[str]:
    """Ensures the official MediaPipe float16 FaceLandmarker model asset exists locally."""
    model_file = Path(target_path).resolve()
    if model_file.exists() and model_file.stat().st_size > 1_000_000:
        return str(model_file)

    model_file.parent.mkdir(parents=True, exist_ok=True)
    temp_target = model_file.with_suffix(".download.tmp")

    logger.info("Downloading official MediaPipe FaceLandmarker model to %s...", model_file)
    try:
        urllib.request.urlretrieve(FACE_LANDMARKER_MODEL_URL, str(temp_target))
        if temp_target.stat().st_size > 1_000_000:
            temp_target.replace(model_file)
            logger.info(
                "Successfully downloaded and verified %s (%d bytes)",
                model_file,
                model_file.stat().st_size,
            )
            return str(model_file)
        if temp_target.exists():
            temp_target.unlink()
    except Exception as exc:
        logger.warning("Could not download face_landmarker.task asset: %s", exc)
        if temp_target.exists():
            temp_target.unlink()

    return None


def compute_face_scale(
    forehead_xy: np.ndarray,
    chin_xy: np.ndarray,
    left_eye_outer_xy: Optional[np.ndarray] = None,
    right_eye_outer_xy: Optional[np.ndarray] = None,
) -> float:
    """Computes scale ruler from forehead-to-chin distance with eye-span fallback."""
    vertical = float(np.linalg.norm(forehead_xy[:2] - chin_xy[:2]))
    if vertical >= 1e-3:
        return max(vertical, FACE_SCALE_EPS)

    if left_eye_outer_xy is not None and right_eye_outer_xy is not None:
        eye_span = float(np.linalg.norm(left_eye_outer_xy[:2] - right_eye_outer_xy[:2]))
        if eye_span >= 1e-4:
            return max(2.2 * eye_span, FACE_SCALE_EPS)

    return max(vertical, FACE_SCALE_EPS)


def extract_head_pose_normalized(
    transform_matrix: Optional[np.ndarray],
    anchors: np.ndarray,
    face_scale: float,
) -> Tuple[float, float, float]:
    """Extracts normalized (yaw, pitch, roll) in [-1.0, 1.0] (deg / 45.0)."""
    if transform_matrix is not None:
        mat = np.asarray(transform_matrix, dtype=np.float64)
        if mat.shape == (4, 4) and np.all(np.isfinite(mat[:3, :3])):
            r = mat[:3, :3]
            pitch_deg = math.degrees(math.atan2(float(r[2, 1]), float(r[2, 2])))
            yaw_deg = math.degrees(math.atan2(float(-r[2, 0]), math.sqrt(float(r[2, 1] ** 2 + r[2, 2] ** 2))))
            roll_deg = math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
            return (
                float(np.clip(yaw_deg / 45.0, -1.0, 1.0)),
                float(np.clip(pitch_deg / 45.0, -1.0, 1.0)),
                float(np.clip(roll_deg / 45.0, -1.0, 1.0)),
            )

    scale = max(float(face_scale), FACE_SCALE_EPS)
    nose_xy = anchors[2, :2]
    r_ear_xy = anchors[6, :2]
    l_ear_xy = anchors[7, :2]
    ear_mid = 0.5 * (r_ear_xy + l_ear_xy)

    yaw = float(np.clip(((nose_xy[0] - ear_mid[0]) / scale) * 2.5, -1.0, 1.0))
    pitch = float(np.clip(((nose_xy[1] - ear_mid[1]) / scale) * 2.5, -1.0, 1.0))

    dx = float(l_ear_xy[0] - r_ear_xy[0])
    dy = float(l_ear_xy[1] - r_ear_xy[1])
    if dx < 0.0:
        dx, dy = -dx, -dy
    roll_deg = math.degrees(math.atan2(dy, max(abs(dx), 1e-6)))
    roll = float(np.clip(roll_deg / 45.0, -1.0, 1.0))
    return yaw, pitch, roll


def compute_hand_face_relation(
    hand: SingleHandData,
    face: FaceContextData,
    image_shape: Tuple[int, int],
) -> HandFaceRelation:
    """Computes scale- and translation-invariant multi-point hand-to-face spatial features.

    For each of the 6 canonical facial zones, evaluates the minimum pairwise 2D Euclidean
    distance between the 4 hand contact points and all anatomical landmarks belonging to
    that zone, normalized by `face.face_scale`, and snaps the tether to the winning pair.
    """
    del image_shape
    scale = max(float(face.face_scale), FACE_SCALE_EPS)

    nose_xy = face.nose[:2].astype(np.float64)
    palm_xy = hand.raw_landmarks[HAND_PALM_CENTER, :2].astype(np.float64)
    index_xy = hand.raw_landmarks[HAND_INDEX_TIP, :2].astype(np.float64)

    palm_rel = np.clip((palm_xy - nose_xy) / scale, -4.0, 4.0).astype(np.float32)
    index_rel = np.clip((index_xy - nose_xy) / scale, -4.0, 4.0).astype(np.float32)

    contact_pts = hand.raw_landmarks[list(HAND_CONTACT_INDICES), :2].astype(np.float64)
    contact_px = hand.pixel_landmarks[list(HAND_CONTACT_INDICES)]

    zone_lms = face.zone_landmarks
    zone_pxs = face.zone_pixel_landmarks

    zone_distances = np.empty(len(FACE_ZONE_NAMES), dtype=np.float32)
    best_dist = float("inf")
    best_zone: FaceZoneLiteral = "away"
    best_hand_px: Tuple[int, int] = (int(contact_px[0, 0]), int(contact_px[0, 1]))
    best_face_px: Tuple[int, int] = (int(face.pixel_anchors[2, 0]), int(face.pixel_anchors[2, 1]))

    for z_idx, z_name in enumerate(FACE_ZONE_NAMES):
        z_pts = zone_lms[z_name][:, :2].astype(np.float64)
        z_px = zone_pxs[z_name]
        diff = contact_pts[:, np.newaxis, :] - z_pts[np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=-1) / scale
        flat_min = int(np.argmin(dists))
        h_i, p_i = divmod(flat_min, z_pts.shape[0])
        d_val = float(np.clip(dists[h_i, p_i], 0.0, 4.0))
        zone_distances[z_idx] = d_val

        if d_val < best_dist:
            best_dist = d_val
            best_zone = z_name  # type: ignore[assignment]
            best_hand_px = (int(contact_px[h_i, 0]), int(contact_px[h_i, 1]))
            best_face_px = (int(z_px[p_i, 0]), int(z_px[p_i, 1]))

    if best_dist <= CONTACT_THRESHOLD:
        proximity_tier: ProximityTierLiteral = "contact"
        final_zone: FaceZoneLiteral = best_zone
    elif best_dist <= NEAR_THRESHOLD:
        proximity_tier = "near"
        final_zone = best_zone
    else:
        proximity_tier = "away"
        final_zone = "away"

    return HandFaceRelation(
        handedness=hand.handedness,
        palm_rel_xy=palm_rel,
        index_rel_xy=index_rel,
        zone_distances=zone_distances,
        closest_zone=final_zone,
        closest_distance=float(best_dist),
        closest_hand_point_px=best_hand_px,
        closest_face_point_px=best_face_px,
        proximity_tier=proximity_tier,
    )


class FaceContextTracker:
    """Low-latency MediaPipe FaceLandmarker wrapper emitting 66 anatomical landmarks and 7 NMMs."""

    def __init__(
        self,
        model_path: Optional[str] = "models/face_landmarker.task",
        face_inference_width: int = 256,
        min_detection_confidence: float = 0.45,
        min_presence_confidence: float = 0.45,
        min_tracking_confidence: float = 0.45,
        enable_smoothing: bool = True,
        delegate: Literal["auto", "gpu", "cpu"] = "auto",
        cpu_num_threads: Optional[int] = None,
    ) -> None:
        self.model_path = model_path
        self.face_inference_width = int(face_inference_width)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_presence_confidence = float(min_presence_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.enable_smoothing = bool(enable_smoothing)
        self.delegate: Literal["auto", "gpu", "cpu"] = delegate
        self.cpu_num_threads: int = (
            int(cpu_num_threads)
            if cpu_num_threads is not None
            else max(2, min(4, (os.cpu_count() or 4) // 4))
        )
        self.active_delegate: str = "none"

        self._mesh_filter = OneEuroFilter(min_cutoff=1.5, beta=0.05, d_cutoff=1.0)
        self._landmarker: Any = None
        self._last_timestamp_ms: int = 0
        self._last_face: Optional[FaceContextData] = None
        self._is_initialized: bool = False

        self._init_landmarker()

    def _create_face_landmarker(self, resolved: str, use_gpu: bool) -> Any:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if use_gpu:
            base_options = python.BaseOptions(
                model_asset_path=resolved,
                delegate=python.BaseOptions.Delegate.GPU,
            )
        else:
            kwargs: Dict[str, Any] = {
                "model_asset_path": resolved,
                "delegate": python.BaseOptions.Delegate.CPU,
            }
            try:
                base_options = python.BaseOptions(**kwargs, cpu_num_threads=self.cpu_num_threads)
            except TypeError:
                base_options = python.BaseOptions(**kwargs)

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=self.min_detection_confidence,
            min_face_presence_confidence=self.min_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        return vision.FaceLandmarker.create_from_options(options)

    def _init_landmarker(self) -> None:
        resolved = ensure_face_model_asset(self.model_path or "models/face_landmarker.task")
        if resolved is None:
            logger.warning("FaceLandmarker model unavailable; face context tracking disabled.")
            return

        force_cpu = os.environ.get("SIGN_VISION_CPU_ONLY") == "1" or sys.platform == "darwin"
        try_gpu = (self.delegate == "gpu") or (self.delegate == "auto" and not force_cpu)

        if try_gpu:
            try:
                self._landmarker = self._create_face_landmarker(resolved, use_gpu=True)
                self._is_initialized = True
                self.active_delegate = "gpu"
                logger.info(
                    "Initialized MediaPipe FaceLandmarker (GPU, 66-point selective mesh, width=%dpx).",
                    self.face_inference_width,
                )
                return
            except Exception as exc:
                logger.info("FaceLandmarker GPU delegate unavailable (%s); falling back to CPU XNNPACK.", exc)

        try:
            self._landmarker = self._create_face_landmarker(resolved, use_gpu=False)
            self._is_initialized = True
            self.active_delegate = f"cpu-{self.cpu_num_threads}t"
            logger.info(
                "Initialized MediaPipe FaceLandmarker (CPU %d threads, 66-point selective mesh, width=%dpx).",
                self.cpu_num_threads,
                self.face_inference_width,
            )
        except Exception as exc:
            logger.warning("Failed to initialize MediaPipe FaceLandmarker: %s", exc)
            self._landmarker = None
            self._is_initialized = False
            self.active_delegate = "none"

    @property
    def is_available(self) -> bool:
        return self._is_initialized and self._landmarker is not None

    @property
    def last_face(self) -> Optional[FaceContextData]:
        return self._last_face

    def process_frame(
        self,
        rgb_frame: np.ndarray,
        timestamp_ms: int,
        full_image_shape: Tuple[int, int],
    ) -> Tuple[Optional[FaceContextData], float]:
        """Runs downscaled face inference and returns `(FaceContextData | None, latency_ms)`."""
        if not self.is_available:
            return None, 0.0

        t0 = time.perf_counter()
        in_h, in_w = rgb_frame.shape[:2]
        if self.face_inference_width > 0 and self.face_inference_width < in_w:
            target_w = self.face_inference_width
            target_h = max(1, int(round(in_h * (target_w / float(in_w)))))
            small_rgb = np.ascontiguousarray(cv2.resize(rgb_frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR))
        else:
            small_rgb = np.ascontiguousarray(rgb_frame)

        cur_ts = int(timestamp_ms)
        if cur_ts <= self._last_timestamp_ms:
            cur_ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = cur_ts

        import mediapipe as mp

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
        result = self._landmarker.detect_for_video(mp_image, cur_ts)

        if not result.face_landmarks:
            self._mesh_filter.reset()
            self._last_face = None
            return None, (time.perf_counter() - t0) * 1000.0

        lm_list = result.face_landmarks[0]
        raw_mesh = np.array(
            [[lm_list[i].x, lm_list[i].y, lm_list[i].z] for i in FACE_MESH_INDICES],
            dtype=np.float32,
        )

        if self.enable_smoothing:
            mesh_landmarks = self._mesh_filter.filter(raw_mesh, cur_ts / 1000.0)
        else:
            mesh_landmarks = raw_mesh

        anchors = mesh_landmarks[list(PRIMARY_ANCHOR_LOCAL_INDICES)].copy()

        right_eye_outer = mesh_landmarks[22, :2]
        left_eye_outer = mesh_landmarks[27, :2]
        face_scale = compute_face_scale(anchors[0, :2], anchors[5, :2], left_eye_outer, right_eye_outer)

        full_h, full_w = full_image_shape[:2]
        mesh_pixel_landmarks = np.empty((FACE_MESH_LANDMARK_COUNT, 2), dtype=np.int32)
        mesh_pixel_landmarks[:, 0] = np.clip(np.round(mesh_landmarks[:, 0] * full_w), 0, max(full_w - 1, 0)).astype(np.int32)
        mesh_pixel_landmarks[:, 1] = np.clip(np.round(mesh_landmarks[:, 1] * full_h), 0, max(full_h - 1, 0)).astype(np.int32)
        pixel_anchors = mesh_pixel_landmarks[list(PRIMARY_ANCHOR_LOCAL_INDICES)].copy()

        blend_map: Dict[str, float] = {}
        if result.face_blendshapes:
            for cat in result.face_blendshapes[0]:
                blend_map[cat.category_name] = float(cat.score)

        brow_raise = float(
            np.clip(
                (
                    blend_map.get("browInnerUp", 0.0)
                    + blend_map.get("browOuterUpLeft", 0.0)
                    + blend_map.get("browOuterUpRight", 0.0)
                )
                / 3.0,
                0.0,
                1.0,
            )
        )
        brow_furrow = float(
            np.clip(
                (blend_map.get("browDownLeft", 0.0) + blend_map.get("browDownRight", 0.0)) * 0.5,
                0.0,
                1.0,
            )
        )
        mouth_open = float(np.clip(blend_map.get("jawOpen", 0.0), 0.0, 1.0))
        mouth_pucker = float(np.clip(blend_map.get("mouthPucker", 0.0), 0.0, 1.0))

        transform_mat = result.facial_transformation_matrixes[0] if result.facial_transformation_matrixes else None
        head_yaw, head_pitch, head_roll = extract_head_pose_normalized(transform_mat, anchors, face_scale)

        nmm = np.array(
            [brow_raise, brow_furrow, mouth_open, mouth_pucker, head_yaw, head_pitch, head_roll],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(nmm)):
            nmm = np.nan_to_num(nmm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        face_data = FaceContextData(
            anchors=anchors,
            pixel_anchors=pixel_anchors,
            face_scale=float(face_scale),
            non_manual_markers=nmm,
            confidence=1.0,
            mesh_landmarks=mesh_landmarks,
            mesh_pixel_landmarks=mesh_pixel_landmarks,
        )
        self._last_face = face_data
        return face_data, (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        """Releases FaceLandmarker resources and resets filters."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        self._is_initialized = False
        self._last_face = None
        self._mesh_filter.reset()
