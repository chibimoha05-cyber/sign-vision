"""Data contracts and schema definitions for the sign language tracking pipeline.

Provides strongly-typed dataclasses and pure functions that define the canonical
182-dimensional symmetric two-hand + facial context feature vector (v4_182),
single-hand data containers, facial anchor / non-manual marker containers,
hand-to-face spatial relations, and frame-level outputs emitted by the engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple
import numpy as np

LANDMARK_COUNT = 21
COORDINATES_PER_LANDMARK = 3
HAND_COORDINATE_DIM = LANDMARK_COUNT * COORDINATES_PER_LANDMARK
FINGER_COUNT = 5
SPLAY_COUNT = 4
PINCH_COUNT = 4
PRESENCE_DIM = 2

HAND_FEATURE_DIM_V2 = HAND_COORDINATE_DIM + FINGER_COUNT
GLOBAL_KINEMATIC_DIM_V2 = 6
HAND_FEATURE_DIM = HAND_COORDINATE_DIM + FINGER_COUNT + SPLAY_COUNT + PINCH_COUNT

FACE_ANCHOR_COUNT = 8
FACE_MESH_LANDMARK_COUNT = 66
FACE_ZONE_COUNT = 6
FACE_PRESENCE_DIM = 1
HAND_FACE_RELATION_DIM = 10
NON_MANUAL_MARKER_DIM = 7
FACE_TOTAL_DIM = FACE_PRESENCE_DIM + (2 * HAND_FACE_RELATION_DIM) + NON_MANUAL_MARKER_DIM

FEATURE_DIM_V1 = 128
FEATURE_DIM_V2 = 144
FEATURE_DIM_V3 = PRESENCE_DIM + (2 * HAND_FEATURE_DIM)
FEATURE_DIM_V4 = FEATURE_DIM_V3 + FACE_TOTAL_DIM
TOTAL_FEATURE_DIM = FEATURE_DIM_V4
SCHEMA_VERSION = "v4_182"

LEFT_BLOCK_START = PRESENCE_DIM
LEFT_BLOCK_END = LEFT_BLOCK_START + HAND_FEATURE_DIM
RIGHT_BLOCK_START = LEFT_BLOCK_END
RIGHT_BLOCK_END = RIGHT_BLOCK_START + HAND_FEATURE_DIM

FACE_PRESENCE_IDX = RIGHT_BLOCK_END
LEFT_FACE_START = FACE_PRESENCE_IDX + FACE_PRESENCE_DIM
LEFT_FACE_END = LEFT_FACE_START + HAND_FACE_RELATION_DIM
RIGHT_FACE_START = LEFT_FACE_END
RIGHT_FACE_END = RIGHT_FACE_START + HAND_FACE_RELATION_DIM
NMM_START = RIGHT_FACE_END
NMM_END = NMM_START + NON_MANUAL_MARKER_DIM

FACE_ZONE_NAMES: Tuple[str, ...] = ("forehead", "eyes", "nose", "mouth", "chin", "ear")
FACE_ZONE_SLICES: Dict[str, slice] = {
    "forehead": slice(0, 10),
    "eyes": slice(10, 32),
    "nose": slice(32, 40),
    "mouth": slice(40, 48),
    "chin": slice(48, 58),
    "ear": slice(58, 66),
}
FaceZoneLiteral = Literal["forehead", "eyes", "nose", "mouth", "chin", "ear", "away"]
ProximityTierLiteral = Literal["contact", "near", "away"]


@dataclass(slots=True)
class SingleHandData:
    """Tracking result, metric world landmarks, and biomechanical features for one hand."""

    handedness: Literal["Left", "Right"]
    confidence: float
    raw_landmarks: np.ndarray
    pixel_landmarks: np.ndarray
    normalized_landmarks: np.ndarray
    bounding_box: Tuple[int, int, int, int]
    world_landmarks: Optional[np.ndarray] = None
    finger_curls: Optional[np.ndarray] = None
    finger_splays: Optional[np.ndarray] = None
    pinch_distances: Optional[np.ndarray] = None
    is_coasting: bool = False
    binary_mask: int = 0
    tilt_angle_deg: float = 0.0
    confirmed_gesture: str = "none"
    gesture_state: str = "IDLE"

    def __post_init__(self) -> None:
        if self.raw_landmarks.shape != (LANDMARK_COUNT, 3):
            raise ValueError(f"raw_landmarks shape must be ({LANDMARK_COUNT}, 3), got {self.raw_landmarks.shape}")
        if self.pixel_landmarks.shape != (LANDMARK_COUNT, 2):
            raise ValueError(f"pixel_landmarks shape must be ({LANDMARK_COUNT}, 2), got {self.pixel_landmarks.shape}")
        if self.normalized_landmarks.shape != (LANDMARK_COUNT, 3):
            raise ValueError(f"normalized_landmarks shape must be ({LANDMARK_COUNT}, 3), got {self.normalized_landmarks.shape}")

        if self.world_landmarks is None:
            object.__setattr__(self, "world_landmarks", np.zeros((LANDMARK_COUNT, 3), dtype=np.float32))
        elif self.world_landmarks.shape != (LANDMARK_COUNT, 3):
            raise ValueError(f"world_landmarks shape must be ({LANDMARK_COUNT}, 3), got {self.world_landmarks.shape}")

        if self.finger_curls is None:
            object.__setattr__(self, "finger_curls", np.zeros(FINGER_COUNT, dtype=np.float32))
        elif self.finger_curls.shape != (FINGER_COUNT,):
            raise ValueError(f"finger_curls shape must be ({FINGER_COUNT},), got {self.finger_curls.shape}")

        if self.finger_splays is None:
            object.__setattr__(self, "finger_splays", np.zeros(SPLAY_COUNT, dtype=np.float32))
        elif self.finger_splays.shape != (SPLAY_COUNT,):
            raise ValueError(f"finger_splays shape must be ({SPLAY_COUNT},), got {self.finger_splays.shape}")

        if self.pinch_distances is None:
            object.__setattr__(self, "pinch_distances", np.zeros(PINCH_COUNT, dtype=np.float32))
        elif self.pinch_distances.shape != (PINCH_COUNT,):
            raise ValueError(f"pinch_distances shape must be ({PINCH_COUNT},), got {self.pinch_distances.shape}")


@dataclass(slots=True)
class FaceContextData:
    """Selective 66-point anatomical face mesh, 8 primary anchors, and 7 non-manual markers.

    Primary anchor ordering in `anchors` (8, 3) and `pixel_anchors` (8, 2):
        0: forehead (10)
        1: eyes_center (168)
        2: nose (1)
        3: mouth_upper (13)
        4: mouth_lower (14)
        5: chin (152)
        6: right_ear_cheek (234)
        7: left_ear_cheek (454)

    Structured 66-point mesh (`mesh_landmarks` (66, 3), `mesh_pixel_landmarks` (66, 2))
    is organized contiguously by the 6 canonical zones (`FACE_ZONE_SLICES`).
    """

    anchors: np.ndarray
    pixel_anchors: np.ndarray
    face_scale: float
    non_manual_markers: np.ndarray
    confidence: float = 1.0
    mesh_landmarks: Optional[np.ndarray] = None
    mesh_pixel_landmarks: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.anchors.shape != (FACE_ANCHOR_COUNT, 3):
            raise ValueError(f"anchors shape must be ({FACE_ANCHOR_COUNT}, 3), got {self.anchors.shape}")
        if self.pixel_anchors.shape != (FACE_ANCHOR_COUNT, 2):
            raise ValueError(f"pixel_anchors shape must be ({FACE_ANCHOR_COUNT}, 2), got {self.pixel_anchors.shape}")
        if self.non_manual_markers.shape != (NON_MANUAL_MARKER_DIM,):
            raise ValueError(
                f"non_manual_markers shape must be ({NON_MANUAL_MARKER_DIM},), got {self.non_manual_markers.shape}"
            )
        if self.anchors.dtype != np.float32:
            object.__setattr__(self, "anchors", self.anchors.astype(np.float32))
        if self.non_manual_markers.dtype != np.float32:
            object.__setattr__(self, "non_manual_markers", self.non_manual_markers.astype(np.float32))

        if self.mesh_landmarks is not None:
            if self.mesh_landmarks.shape != (FACE_MESH_LANDMARK_COUNT, 3):
                raise ValueError(
                    f"mesh_landmarks shape must be ({FACE_MESH_LANDMARK_COUNT}, 3), got {self.mesh_landmarks.shape}"
                )
            if self.mesh_landmarks.dtype != np.float32:
                object.__setattr__(self, "mesh_landmarks", self.mesh_landmarks.astype(np.float32))

        if self.mesh_pixel_landmarks is not None:
            if self.mesh_pixel_landmarks.shape != (FACE_MESH_LANDMARK_COUNT, 2):
                raise ValueError(
                    f"mesh_pixel_landmarks shape must be ({FACE_MESH_LANDMARK_COUNT}, 2), got {self.mesh_pixel_landmarks.shape}"
                )
            if self.mesh_pixel_landmarks.dtype != np.int32:
                object.__setattr__(self, "mesh_pixel_landmarks", self.mesh_pixel_landmarks.astype(np.int32))

    @property
    def has_full_mesh(self) -> bool:
        return self.mesh_landmarks is not None and self.mesh_pixel_landmarks is not None

    @property
    def zone_landmarks(self) -> Dict[str, np.ndarray]:
        """Returns normalized `(M_z, 3)` landmark clusters keyed by canonical zone name."""
        if self.mesh_landmarks is not None:
            return {name: self.mesh_landmarks[sl] for name, sl in FACE_ZONE_SLICES.items()}
        return {
            "forehead": self.anchors[0:1],
            "eyes": self.anchors[1:2],
            "nose": self.anchors[2:3],
            "mouth": self.mouth[np.newaxis, :],
            "chin": self.anchors[5:6],
            "ear": self.anchors[6:8],
        }

    @property
    def zone_pixel_landmarks(self) -> Dict[str, np.ndarray]:
        """Returns integer pixel `(M_z, 2)` landmark clusters keyed by canonical zone name."""
        if self.mesh_pixel_landmarks is not None:
            return {name: self.mesh_pixel_landmarks[sl] for name, sl in FACE_ZONE_SLICES.items()}
        mp = np.array([self.mouth_pixel], dtype=np.int32)
        return {
            "forehead": self.pixel_anchors[0:1],
            "eyes": self.pixel_anchors[1:2],
            "nose": self.pixel_anchors[2:3],
            "mouth": mp,
            "chin": self.pixel_anchors[5:6],
            "ear": self.pixel_anchors[6:8],
        }

    @property
    def forehead(self) -> np.ndarray:
        return self.anchors[0]

    @property
    def eyes_center(self) -> np.ndarray:
        return self.anchors[1]

    @property
    def nose(self) -> np.ndarray:
        return self.anchors[2]

    @property
    def mouth(self) -> np.ndarray:
        return ((self.anchors[3] + self.anchors[4]) * 0.5).astype(np.float32)

    @property
    def chin(self) -> np.ndarray:
        return self.anchors[5]

    @property
    def right_ear_cheek(self) -> np.ndarray:
        return self.anchors[6]

    @property
    def left_ear_cheek(self) -> np.ndarray:
        return self.anchors[7]

    @property
    def mouth_pixel(self) -> Tuple[int, int]:
        mx = int(round((int(self.pixel_anchors[3, 0]) + int(self.pixel_anchors[4, 0])) * 0.5))
        my = int(round((int(self.pixel_anchors[3, 1]) + int(self.pixel_anchors[4, 1])) * 0.5))
        return (mx, my)


@dataclass(slots=True)
class HandFaceRelation:
    """Scale- and position-invariant spatial relation between one hand and canonical face zones."""

    handedness: Literal["Left", "Right"]
    palm_rel_xy: np.ndarray
    index_rel_xy: np.ndarray
    zone_distances: np.ndarray
    closest_zone: FaceZoneLiteral
    closest_distance: float
    closest_hand_point_px: Tuple[int, int]
    closest_face_point_px: Tuple[int, int]
    proximity_tier: ProximityTierLiteral = "away"

    def __post_init__(self) -> None:
        if self.palm_rel_xy.shape != (2,):
            raise ValueError(f"palm_rel_xy shape must be (2,), got {self.palm_rel_xy.shape}")
        if self.index_rel_xy.shape != (2,):
            raise ValueError(f"index_rel_xy shape must be (2,), got {self.index_rel_xy.shape}")
        if self.zone_distances.shape != (FACE_ZONE_COUNT,):
            raise ValueError(f"zone_distances shape must be ({FACE_ZONE_COUNT},), got {self.zone_distances.shape}")
        if self.palm_rel_xy.dtype != np.float32:
            object.__setattr__(self, "palm_rel_xy", self.palm_rel_xy.astype(np.float32))
        if self.index_rel_xy.dtype != np.float32:
            object.__setattr__(self, "index_rel_xy", self.index_rel_xy.astype(np.float32))
        if self.zone_distances.dtype != np.float32:
            object.__setattr__(self, "zone_distances", self.zone_distances.astype(np.float32))

    def to_feature_block(self) -> np.ndarray:
        """Packs the 10-float hand-to-face spatial feature slice."""
        block = np.empty(HAND_FACE_RELATION_DIM, dtype=np.float32)
        block[0:2] = self.palm_rel_xy
        block[2:4] = self.index_rel_xy
        block[4:10] = self.zone_distances
        return block


def _encode_hand_block_v3(hand: SingleHandData) -> np.ndarray:
    """Encodes a single hand into the symmetric 76-float hand feature block."""
    block = np.zeros(HAND_FEATURE_DIM, dtype=np.float32)
    block[0:63] = hand.normalized_landmarks.astype(np.float32, copy=False).reshape(-1)
    if hand.finger_curls is not None:
        block[63:68] = hand.finger_curls.astype(np.float32, copy=False)
    if hand.finger_splays is not None:
        block[68:72] = hand.finger_splays.astype(np.float32, copy=False)
    if hand.pinch_distances is not None:
        block[72:76] = hand.pinch_distances.astype(np.float32, copy=False)
    return block


def build_feature_vector_v1(
    left_hand: Optional[SingleHandData],
    right_hand: Optional[SingleHandData],
) -> np.ndarray:
    """Constructs the legacy 128-float feature vector (v1 compatibility)."""
    feature_vec = np.zeros(FEATURE_DIM_V1, dtype=np.float32)
    feature_vec[0] = 1.0 if left_hand is not None else 0.0
    feature_vec[1] = 1.0 if right_hand is not None else 0.0

    if left_hand is not None:
        feature_vec[2:65] = left_hand.normalized_landmarks.astype(np.float32, copy=False).reshape(-1)

    if right_hand is not None:
        feature_vec[65:128] = right_hand.normalized_landmarks.astype(np.float32, copy=False).reshape(-1)

    return feature_vec


def build_feature_vector_v2(
    left_hand: Optional[SingleHandData],
    right_hand: Optional[SingleHandData],
) -> np.ndarray:
    """Constructs the legacy 144-float feature vector (v2 compatibility)."""
    feature_vec = np.zeros(FEATURE_DIM_V2, dtype=np.float32)
    feature_vec[0] = 1.0 if left_hand is not None else 0.0
    feature_vec[1] = 1.0 if right_hand is not None else 0.0

    if left_hand is not None:
        feature_vec[2:65] = left_hand.normalized_landmarks.astype(np.float32, copy=False).reshape(-1)
        if left_hand.finger_curls is not None:
            feature_vec[65:70] = left_hand.finger_curls.astype(np.float32, copy=False)

    if right_hand is not None:
        feature_vec[70:133] = right_hand.normalized_landmarks.astype(np.float32, copy=False).reshape(-1)
        if right_hand.finger_curls is not None:
            feature_vec[133:138] = right_hand.finger_curls.astype(np.float32, copy=False)

    active_hand = right_hand if right_hand is not None else left_hand
    if active_hand is not None:
        if active_hand.finger_splays is not None and len(active_hand.finger_splays) >= 4:
            feature_vec[138:141] = active_hand.finger_splays[1:4]
        if active_hand.pinch_distances is not None and len(active_hand.pinch_distances) >= 4:
            feature_vec[141] = active_hand.pinch_distances[0]
            feature_vec[142] = active_hand.pinch_distances[1]
            feature_vec[143] = active_hand.pinch_distances[3]

    return feature_vec


def build_feature_vector_v3(
    left_hand: Optional[SingleHandData],
    right_hand: Optional[SingleHandData],
) -> np.ndarray:
    """Constructs the legacy symmetric 154-float two-hand feature vector (v3_154 compatibility)."""
    feature_vec = np.zeros(FEATURE_DIM_V3, dtype=np.float32)
    feature_vec[0] = 1.0 if left_hand is not None else 0.0
    feature_vec[1] = 1.0 if right_hand is not None else 0.0

    if left_hand is not None:
        feature_vec[LEFT_BLOCK_START:LEFT_BLOCK_END] = _encode_hand_block_v3(left_hand)

    if right_hand is not None:
        feature_vec[RIGHT_BLOCK_START:RIGHT_BLOCK_END] = _encode_hand_block_v3(right_hand)

    return feature_vec


def build_feature_vector(
    left_hand: Optional[SingleHandData],
    right_hand: Optional[SingleHandData],
    face: Optional[FaceContextData] = None,
    left_face_relation: Optional[HandFaceRelation] = None,
    right_face_relation: Optional[HandFaceRelation] = None,
) -> np.ndarray:
    """Constructs the canonical 182-float hand + face spatial feature vector (v4_182).

    Layout:
        [0..153]   154 values - Symmetric v3_154 two-hand block:
            [0..1]      2 values - Hand presence flags [has_left, has_right]
            [2..77]    76 values - Left hand (63 coords + 5 curls + 4 splays + 4 pinches)
            [78..153]  76 values - Right hand (identical symmetric layout)
        [154]        1 value  - Face presence flag (has_face)
        [155..164]  10 values - Left hand-to-face relation:
            [palm_dx, palm_dy, index_dx, index_dy, d_forehead, d_eyes, d_nose, d_mouth, d_chin, d_ear]
        [165..174]  10 values - Right hand-to-face relation (identical symmetric layout)
        [175..181]   7 values - Non-manual markers:
            [brow_raise, brow_furrow, mouth_open, mouth_pucker, head_yaw, head_pitch, head_roll]

    Total length: 182 float32 values. Missing hands or face slices are deterministically zero-padded.
    """
    feature_vec = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)

    feature_vec[0] = 1.0 if left_hand is not None else 0.0
    feature_vec[1] = 1.0 if right_hand is not None else 0.0

    if left_hand is not None:
        feature_vec[LEFT_BLOCK_START:LEFT_BLOCK_END] = _encode_hand_block_v3(left_hand)

    if right_hand is not None:
        feature_vec[RIGHT_BLOCK_START:RIGHT_BLOCK_END] = _encode_hand_block_v3(right_hand)

    if face is not None:
        feature_vec[FACE_PRESENCE_IDX] = 1.0
        if left_hand is not None and left_face_relation is not None:
            feature_vec[LEFT_FACE_START:LEFT_FACE_END] = left_face_relation.to_feature_block()
        if right_hand is not None and right_face_relation is not None:
            feature_vec[RIGHT_FACE_START:RIGHT_FACE_END] = right_face_relation.to_feature_block()
        feature_vec[NMM_START:NMM_END] = face.non_manual_markers.astype(np.float32, copy=False)

    return feature_vec


@dataclass(slots=True)
class FrameTrackingResult:
    """Canonical frame-level output container from the hand & face tracking engine."""

    frame_index: int
    timestamp_ms: float
    inference_latency_ms: float
    left_hand: Optional[SingleHandData]
    right_hand: Optional[SingleHandData]
    presence_mask: Tuple[int, int]
    feature_vector: np.ndarray
    active_left_gesture: str = "none"
    active_right_gesture: str = "none"
    active_backend: str = "tasks"
    schema_version: str = SCHEMA_VERSION
    face: Optional[FaceContextData] = None
    left_face_relation: Optional[HandFaceRelation] = None
    right_face_relation: Optional[HandFaceRelation] = None
    face_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.feature_vector.shape != (TOTAL_FEATURE_DIM,):
            raise ValueError(f"feature_vector shape must be ({TOTAL_FEATURE_DIM},), got {self.feature_vector.shape}")
        if self.feature_vector.dtype != np.float32:
            object.__setattr__(self, "feature_vector", self.feature_vector.astype(np.float32))

    @property
    def has_any_hand(self) -> bool:
        """True if at least one hand is detected."""
        return self.left_hand is not None or self.right_hand is not None

    @property
    def has_both_hands(self) -> bool:
        """True if both hands are detected."""
        return self.left_hand is not None and self.right_hand is not None

    @property
    def has_face(self) -> bool:
        """True if facial context was detected on this frame."""
        return self.face is not None
