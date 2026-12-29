"""Real-time rule and prototype recognizer for the 12 Iraqi Sign Language gestures.

Uses proximity-gated hand-to-face tiers (`contact` / `near` / `away`), 3-checkpoint
temporal trajectory verification (`START -> MIDDLE -> END`), fingertip/tilt wave
tracking, dynamic peak latching, and strict single-hand vs dual-hand role matching.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple, Union
import numpy as np

from sign_vision.face import CONTACT_THRESHOLD, NEAR_THRESHOLD
from sign_vision.schema import FrameTrackingResult, HandFaceRelation, ProximityTierLiteral, SingleHandData

# Face zone indices: forehead, eyes, nose, mouth, chin, ear
_Z_FOREHEAD = 0
_Z_EYES = 1
_Z_NOSE = 2
_Z_MOUTH = 3
_Z_CHIN = 4
_Z_EAR = 5

_CONTACT_LM_IDS = (0, 4, 5, 8, 9, 12, 17)
_PROTOTYPE_EMBED_DIM = 44
_MIN_TRAJECTORY_FRAMES = 4
_DYNAMIC_LATCH_LABELS = frozenset({"STANDING", "SITTING", "THANK_YOU"})
_DYNAMIC_LATCH_MS = 320.0


@dataclass(slots=True)
class LiveSignState:
    """Frame-level output emitted by `IraqiSignRecognizer`."""

    active_sign: Optional[str]
    confidence: float
    candidate_sign: Optional[str]
    candidate_confidence: float
    candidate_progress: float
    is_holding_last: bool
    scores: Dict[str, float]
    top_candidates: List[Tuple[str, float]] = field(default_factory=list)


@dataclass(slots=True)
class _HandSnap:
    """Compact per-frame snapshot for one hand inside the rolling trajectory window."""

    palm_xy: np.ndarray
    tip_xy: np.ndarray
    top_y: float
    bone_dir_xy: np.ndarray
    tilt_deg: float
    is_open: bool
    is_fist: bool
    is_curled: bool
    is_water_l: bool
    is_food_pinch: bool
    d_forehead: float
    d_eyes: float
    d_nose: float
    d_mouth: float
    d_chin: float
    d_ear: float
    d_min: float
    proximity_tier: ProximityTierLiteral


@dataclass(slots=True)
class _MotionSample:
    ts_ms: float
    left: Optional[_HandSnap]
    right: Optional[_HandSnap]
    hand_sep_norm: Optional[float]
    contact_d_norm: Optional[float]
    min_chin_dist: float
    head_roll: float


@dataclass(slots=True)
class _StageSummary:
    """Summary of one temporal checkpoint (START, MIDDLE, or END) for a hand."""

    palm_xy: np.ndarray
    top_y: float
    d_forehead: float
    d_eyes: float
    d_mouth: float
    d_chin: float
    d_ear: float
    d_min: float
    open_ratio: float
    fist_ratio: float
    curled_ratio: float
    water_ratio: float
    food_ratio: float
    outward_x: float
    tilt_abs: float


@dataclass(slots=True)
class _HandCheckpoints:
    """3-point trajectory summary (START -> MIDDLE -> END) for one hand."""

    n_frames: int
    start: _StageSummary
    middle: _StageSummary
    end: _StageSummary
    dx_start_to_mid: float
    dx_mid_to_end: float
    dx_total: float
    dy_start_to_mid: float
    dy_mid_to_end: float
    dy_total: float
    min_forehead_any: float
    min_mouth_any: float
    min_chin_any: float
    min_ear_any: float
    min_face_any: float


@dataclass(slots=True)
class _DualCheckpoints:
    """3-point trajectory summary for synchronized two-hand signs."""

    n_frames: int
    sep_start: float
    sep_mid: float
    sep_end: float
    contact_start: float
    contact_mid: float
    contact_end: float
    min_chin_start: float
    min_chin_mid: float
    min_chin_end: float
    max_chin_start: float
    avg_y_start: float
    avg_y_mid: float
    avg_y_end: float


@dataclass(slots=True)
class _HandProfile:
    side: str
    hand: SingleHandData
    rel: Optional[HandFaceRelation]
    palm_xy: np.ndarray
    tip_xy: np.ndarray
    palm_size: float
    bone_dir_xy: np.ndarray
    palm_normal_3d: np.ndarray
    ext_4: np.ndarray
    ext_mean: float
    curl_4_mean: float
    curl_4_max: float
    thumb_ext: float
    pinches: np.ndarray
    pinch_mean3: float
    pinch_mean4: float
    tilt_deg: float
    top_y: float
    is_open: bool
    open_score: float
    is_fist: bool
    fist_score: float
    is_curled: bool
    is_water_l: bool
    water_score: float
    is_food_pinch: bool
    food_score: float
    d_forehead: float
    d_eyes: float
    d_nose: float
    d_mouth: float
    d_chin: float
    d_ear: float
    d_min: float
    proximity_tier: ProximityTierLiteral
    up_stroke: float = 0.0
    down_stroke: float = 0.0
    peak_up_stroke: float = 0.0
    peak_down_stroke: float = 0.0
    vy_recent: float = 0.0
    horiz_path: float = 0.0
    vert_path: float = 0.0
    x_span: float = 0.0
    x_reversals: int = 0
    tip_horiz_path: float = 0.0
    tip_x_span: float = 0.0
    tip_x_reversals: int = 0
    tilt_span: float = 0.0
    tilt_reversals: int = 0
    total_path: float = 0.0
    ckpt: Optional[_HandCheckpoints] = None


def _zone_dist(rel: Optional[HandFaceRelation], zone_idx: int) -> float:
    if rel is None or rel.zone_distances is None or len(rel.zone_distances) <= zone_idx:
        return 4.0
    return float(rel.zone_distances[zone_idx])


def _infer_proximity_tier(rel: Optional[HandFaceRelation], d_min: float) -> ProximityTierLiteral:
    if rel is None:
        return "away"
    if d_min <= CONTACT_THRESHOLD:
        return "contact"
    if d_min <= NEAR_THRESHOLD:
        return "near"
    return "away"


def _count_reversals(steps: np.ndarray, threshold: float) -> int:
    reversals = 0
    last_dir = 0
    accum = 0.0
    for d in steps:
        accum += float(d)
        if abs(accum) >= threshold:
            cur_dir = 1 if accum > 0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                reversals += 1
            last_dir = cur_dir
            accum = 0.0
    return reversals


def _compute_3d_finger_extensions(hand: SingleHandData) -> Tuple[np.ndarray, np.ndarray]:
    """Return 4-finger extension ratios in [0, 1] and the unit 3D palm normal."""
    curls = hand.finger_curls if hand.finger_curls is not None else np.zeros(5, dtype=np.float32)
    w = hand.world_landmarks
    use_world = w is not None and w.shape == (21, 3) and bool(np.any(np.abs(w) > 1e-5))
    pts = w if use_world else hand.raw_landmarks

    ext_4 = np.empty(4, dtype=np.float32)
    chains = ((5, 6, 8, 1), (9, 10, 12, 2), (13, 14, 16, 3), (17, 18, 20, 4))
    for mcp_i, pip_i, tip_i, c_idx in chains:
        c2d = float(curls[c_idx])
        if use_world:
            v1 = pts[pip_i] - pts[mcp_i]
            v2 = pts[tip_i] - pts[pip_i]
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 1e-6 and n2 > 1e-6:
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                ang_ext = (cos_a + 1.0) * 0.5
                ext_4[c_idx - 1] = float(np.clip(max(c2d, 0.45 * c2d + 0.55 * ang_ext), 0.0, 1.0))
            else:
                ext_4[c_idx - 1] = c2d
        else:
            ext_4[c_idx - 1] = c2d

    u1 = pts[5] - pts[0]
    u2 = pts[17] - pts[0]
    normal = np.cross(u1, u2).astype(np.float32)
    n_norm = float(np.linalg.norm(normal))
    if n_norm > 1e-6:
        normal = normal / n_norm
    else:
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    return ext_4, normal


def _build_hand_profile(
    side: str,
    hand: SingleHandData,
    rel: Optional[HandFaceRelation],
) -> _HandProfile:
    raw = hand.raw_landmarks
    palm_xy = ((raw[0, :2] + raw[9, :2]) * 0.5).astype(np.float32)
    tip_xy = ((raw[8, :2] + raw[12, :2]) * 0.5).astype(np.float32)
    bone_vec = (raw[9, :2] - raw[0, :2]).astype(np.float32)
    palm_size = float(np.linalg.norm(bone_vec))
    bone_dir = bone_vec / max(palm_size, 1e-5)

    curls = hand.finger_curls if hand.finger_curls is not None else np.zeros(5, dtype=np.float32)
    pinches = (
        hand.pinch_distances
        if (hand.pinch_distances is not None and len(hand.pinch_distances) >= 4)
        else np.full(4, 0.55, dtype=np.float32)
    )

    ext_4, palm_normal = _compute_3d_finger_extensions(hand)
    ext_mean = float(np.mean(ext_4))
    curl_4_mean = float(np.mean(curls[1:5]))
    curl_4_max = float(np.max(curls[1:5]))
    thumb_ext = float(curls[0])
    pinch_mean3 = float(np.mean(pinches[:3]))
    pinch_mean4 = float(np.mean(pinches[:4]))

    open_ok = (
        (ext_mean >= 0.52 and float(np.min(ext_4)) >= 0.36)
        or (hand.binary_mask in (15, 31) and ext_mean >= 0.46)
        or (curl_4_mean >= 0.50 and float(np.min(curls[1:5])) >= 0.34)
    )
    open_score = float(np.clip((ext_mean - 0.38) / 0.48, 0.0, 1.0)) if open_ok else 0.0

    # Ignore thumb curl for fist checks since the thumb wraps outside the fingers.
    fist_ok = (
        (curl_4_mean <= 0.38 and curl_4_max <= 0.52 and ext_mean <= 0.54)
        or (hand.binary_mask in (0, 16) and curl_4_mean <= 0.44)
    )
    fist_score = float(np.clip((0.52 - curl_4_mean) / 0.40, 0.0, 1.0)) if fist_ok else 0.0
    curled_ok = fist_ok or (curl_4_mean <= 0.46 and not open_ok)

    idx_ext = max(float(curls[1]), float(ext_4[0]))
    others_2d = float(np.mean(curls[2:5]))
    others_3d = float(np.mean(ext_4[1:4]))
    water_ok = (
        idx_ext >= 0.54
        and others_2d <= 0.42
        and float(np.max(curls[2:5])) <= 0.54
        and others_3d <= 0.56
        and float(pinches[0]) >= 0.22
    )
    water_score = (
        float(np.clip(0.45 * idx_ext + 0.20 * max(thumb_ext, 0.5) + 0.35 * (1.0 - others_2d), 0.0, 1.0))
        if water_ok
        else 0.0
    )

    # Bunched fingertips converging toward the thumb tip.
    food_ok = (
        not water_ok
        and float(pinches[0]) <= 0.38
        and pinch_mean3 <= 0.42
        and pinch_mean4 <= 0.44
        and (not fist_ok or float(pinches[0]) <= 0.24)
    )
    food_score = float(np.clip((0.46 - pinch_mean3) / 0.26, 0.0, 1.0)) if food_ok else 0.0

    d_fh = _zone_dist(rel, _Z_FOREHEAD)
    d_ey = _zone_dist(rel, _Z_EYES)
    d_ns = _zone_dist(rel, _Z_NOSE)
    d_mo = _zone_dist(rel, _Z_MOUTH)
    d_ch = _zone_dist(rel, _Z_CHIN)
    d_er = _zone_dist(rel, _Z_EAR)
    d_min = float(rel.closest_distance) if rel is not None else 4.0
    prox_tier = _infer_proximity_tier(rel, d_min)

    return _HandProfile(
        side=side,
        hand=hand,
        rel=rel,
        palm_xy=palm_xy,
        tip_xy=tip_xy,
        palm_size=palm_size,
        bone_dir_xy=bone_dir,
        palm_normal_3d=palm_normal,
        ext_4=ext_4,
        ext_mean=ext_mean,
        curl_4_mean=curl_4_mean,
        curl_4_max=curl_4_max,
        thumb_ext=thumb_ext,
        pinches=pinches,
        pinch_mean3=pinch_mean3,
        pinch_mean4=pinch_mean4,
        tilt_deg=float(hand.tilt_angle_deg),
        top_y=float(np.min(raw[:, 1])),
        is_open=open_ok,
        open_score=open_score,
        is_fist=fist_ok,
        fist_score=fist_score,
        is_curled=curled_ok,
        is_water_l=water_ok,
        water_score=water_score,
        is_food_pinch=food_ok,
        food_score=food_score,
        d_forehead=d_fh,
        d_eyes=d_ey,
        d_nose=d_ns,
        d_mouth=d_mo,
        d_chin=d_ch,
        d_ear=d_er,
        d_min=d_min,
        proximity_tier=prox_tier,
    )


def _to_snap(hp: _HandProfile) -> _HandSnap:
    return _HandSnap(
        palm_xy=hp.palm_xy.copy(),
        tip_xy=hp.tip_xy.copy(),
        top_y=hp.top_y,
        bone_dir_xy=hp.bone_dir_xy.copy(),
        tilt_deg=hp.tilt_deg,
        is_open=hp.is_open,
        is_fist=hp.is_fist,
        is_curled=hp.is_curled,
        is_water_l=hp.is_water_l,
        is_food_pinch=hp.is_food_pinch,
        d_forehead=hp.d_forehead,
        d_eyes=hp.d_eyes,
        d_nose=hp.d_nose,
        d_mouth=hp.d_mouth,
        d_chin=hp.d_chin,
        d_ear=hp.d_ear,
        d_min=hp.d_min,
        proximity_tier=hp.proximity_tier,
    )


def _summarize_stage(snaps: List[_HandSnap]) -> _StageSummary:
    n = float(len(snaps))
    palm_xy = np.mean([s.palm_xy for s in snaps], axis=0).astype(np.float32)
    return _StageSummary(
        palm_xy=palm_xy,
        top_y=float(np.mean([s.top_y for s in snaps])),
        d_forehead=float(min(s.d_forehead for s in snaps)),
        d_eyes=float(min(s.d_eyes for s in snaps)),
        d_mouth=float(min(s.d_mouth for s in snaps)),
        d_chin=float(min(s.d_chin for s in snaps)),
        d_ear=float(min(s.d_ear for s in snaps)),
        d_min=float(min(s.d_min for s in snaps)),
        open_ratio=sum(1 for s in snaps if s.is_open) / n,
        fist_ratio=sum(1 for s in snaps if s.is_fist) / n,
        curled_ratio=sum(1 for s in snaps if s.is_curled) / n,
        water_ratio=sum(1 for s in snaps if s.is_water_l) / n,
        food_ratio=sum(1 for s in snaps if s.is_food_pinch) / n,
        outward_x=float(np.mean([float(s.bone_dir_xy[0]) for s in snaps])),
        tilt_abs=float(np.mean([abs(s.tilt_deg) for s in snaps])),
    )


def _split_three_stages(items: List[_HandSnap]) -> Tuple[List[_HandSnap], List[_HandSnap], List[_HandSnap]]:
    n = len(items)
    t1 = max(1, n // 3)
    t2 = max(t1 + 1, (2 * n) // 3)
    if t2 >= n:
        t2 = n - 1
    return items[:t1], items[t1:t2], items[t2:]


def _min_inter_hand_distance(left: SingleHandData, right: SingleHandData, scale_ref: float) -> float:
    """Minimum pairwise 2D distance between key anatomical contact points of Left & Right hands."""
    pts_l = left.raw_landmarks[list(_CONTACT_LM_IDS), :2]
    pts_r = right.raw_landmarks[list(_CONTACT_LM_IDS), :2]
    diff = pts_l[:, np.newaxis, :] - pts_r[np.newaxis, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    return float(np.min(dists)) / max(scale_ref, 0.12)


class IraqiSignRecognizer:
    """Real-time recognizer for the 12 Iraqi signs using 3-checkpoint zone & role matching."""

    def __init__(
        self,
        *,
        window_ms: float = 820.0,
        confirm_frames: int = 3,
        min_confidence: float = 0.54,
        hold_ms: float = 2400.0,
        switch_margin: float = 0.07,
        prototypes_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.window_ms = float(window_ms)
        self.confirm_frames = max(2, int(confirm_frames))
        self.min_confidence = float(min_confidence)
        self.hold_ms = float(hold_ms)
        self.switch_margin = float(switch_margin)

        self._history: Deque[_MotionSample] = deque(maxlen=90)
        self._embed_history: Deque[np.ndarray] = deque(maxlen=45)
        self._ema_scores: Dict[str, float] = {}
        self._dynamic_latch: Dict[str, Tuple[float, float]] = {}
        self._candidate: Optional[str] = None
        self._candidate_streak: int = 0
        self._active_sign: Optional[str] = None
        self._active_conf: float = 0.0
        self._last_active_ts_ms: float = 0.0
        self._last_non_sit_sign_ts_ms: float = -10_000.0
        self._last_ts_ms: float = 0.0

        self.prototypes_path: Optional[Path] = Path(prototypes_path) if prototypes_path is not None else None
        self._prototypes: Dict[str, List[np.ndarray]] = {}
        if self.prototypes_path is not None and self.prototypes_path.exists():
            self.load_prototypes(self.prototypes_path)

    @property
    def prototype_counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self._prototypes.items() if v}

    def reset(self) -> None:
        """Clears rolling motion history and active sign state (preserves learned prototypes)."""
        self._history.clear()
        self._embed_history.clear()
        self._ema_scores.clear()
        self._dynamic_latch.clear()
        self._candidate = None
        self._candidate_streak = 0
        self._active_sign = None
        self._active_conf = 0.0
        self._last_active_ts_ms = 0.0
        self._last_non_sit_sign_ts_ms = -10_000.0

    def build_window_embedding(self) -> Optional[np.ndarray]:
        """Build a 44-D L2-normalized pose and delta descriptor for the current window."""
        if len(self._embed_history) < 3:
            return None
        arr = np.stack(list(self._embed_history)[-24:], axis=0)  # (T, 22)
        mean_pose = np.mean(arr[-8:], axis=0)
        delta_pose = arr[-1] - arr[0]
        emb = np.concatenate([mean_pose, delta_pose], axis=0).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm < 1e-6:
            return None
        return (emb / norm).astype(np.float32)

    def register_personal_prototype(self, label: str, max_per_label: int = 5) -> bool:
        """Captures the current window's pose+motion embedding as a personal prototype for `label`."""
        emb = self.build_window_embedding()
        if emb is None:
            return False
        bucket = self._prototypes.setdefault(label, [])
        bucket.append(emb)
        if len(bucket) > max_per_label:
            del bucket[0]
        if self.prototypes_path is not None:
            self.save_prototypes(self.prototypes_path)
        return True

    def clear_personal_prototypes(self, label: Optional[str] = None) -> None:
        if label is None:
            self._prototypes.clear()
        else:
            self._prototypes.pop(label, None)
        if self.prototypes_path is not None:
            self.save_prototypes(self.prototypes_path)

    def save_prototypes(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {lbl: np.stack(vecs, axis=0) for lbl, vecs in self._prototypes.items() if vecs}
        np.savez_compressed(out, **payload)
        return out

    def load_prototypes(self, path: Union[str, Path]) -> None:
        p = Path(path)
        if not p.exists():
            return
        try:
            with np.load(p, allow_pickle=False) as arc:
                self._prototypes = {
                    k: [row.astype(np.float32) for row in arc[k]]
                    for k in arc.files
                    if arc[k].ndim == 2 and arc[k].shape[1] == _PROTOTYPE_EMBED_DIM
                }
        except Exception:
            self._prototypes = {}

    def _frame_pose_descriptor(
        self,
        profiles: Dict[str, _HandProfile],
        head_roll: float,
        scale_ref: float,
    ) -> np.ndarray:
        """Compact 22-D scale-invariant frame descriptor for prototype matching."""
        desc = np.zeros(22, dtype=np.float32)
        for offset, side in ((0, "Left"), (10, "Right")):
            hp = profiles.get(side)
            if hp is None:
                continue
            desc[offset] = 1.0
            desc[offset + 1 : offset + 5] = hp.ext_4
            desc[offset + 5] = hp.pinch_mean3
            desc[offset + 6 : offset + 8] = hp.bone_dir_xy
            desc[offset + 8] = float(np.clip(hp.d_chin / 2.0, 0.0, 1.5))
            desc[offset + 9] = float(np.clip(hp.d_forehead / 2.0, 0.0, 1.5))
        if "Left" in profiles and "Right" in profiles:
            diff = (profiles["Right"].palm_xy - profiles["Left"].palm_xy) / max(scale_ref, 0.16)
            desc[20] = float(np.clip(np.linalg.norm(diff), 0.0, 3.0))
        desc[21] = float(head_roll)
        return desc

    def _populate_stroke_and_checkpoints(self, hp: _HandProfile, scale_ref: float) -> None:
        snaps: List[_HandSnap] = []
        for s in self._history:
            snap = s.left if hp.side == "Left" else s.right
            if snap is not None:
                snaps.append(snap)

        if len(snaps) < 3:
            return

        inv_s = 1.0 / max(scale_ref, 0.16)
        arr = np.stack([s.palm_xy for s in snaps], axis=0)
        tip_arr = np.stack([s.tip_xy for s in snaps], axis=0)
        tilts = np.array([s.tilt_deg for s in snaps], dtype=np.float32)

        xs = arr[:, 0]
        ys = arr[:, 1]
        tip_xs = tip_arr[:, 0]

        diffs = np.diff(arr, axis=0)
        dx_steps = diffs[:, 0] * inv_s
        dy_steps = diffs[:, 1] * inv_s
        tip_dx_steps = np.diff(tip_xs) * inv_s
        tilt_steps = np.diff(tilts)

        hp.horiz_path = float(np.sum(np.abs(dx_steps)))
        hp.vert_path = float(np.sum(np.abs(dy_steps)))
        hp.total_path = float(np.sum(np.linalg.norm(diffs, axis=1))) * inv_s
        hp.x_span = float(np.max(xs) - np.min(xs)) * inv_s
        hp.x_reversals = _count_reversals(dx_steps, threshold=0.045)

        # Fingertip & wrist-tilt wave tracking (essential when elbow/wrist stays still while waving)
        hp.tip_horiz_path = float(np.sum(np.abs(tip_dx_steps)))
        hp.tip_x_span = float(np.max(tip_xs) - np.min(tip_xs)) * inv_s
        hp.tip_x_reversals = _count_reversals(tip_dx_steps, threshold=0.042)
        hp.tilt_span = float(np.max(tilts) - np.min(tilts))
        hp.tilt_reversals = _count_reversals(tilt_steps, threshold=8.0)

        if len(dy_steps) >= 2:
            hp.vy_recent = float(0.35 * dy_steps[-2] + 0.65 * dy_steps[-1])
        else:
            hp.vy_recent = float(dy_steps[-1])

        # Walk back to the last vertical turning point so prep motion does not cancel the stroke.
        jitter_tol = 0.014
        if hp.vy_recent < -0.002:
            k = len(ys) - 1
            peak_bottom = float(ys[-1])
            while k > 0 and (float(ys[k - 1]) - float(ys[k])) * inv_s >= -jitter_tol:
                k -= 1
                peak_bottom = max(peak_bottom, float(ys[k]))
            hp.up_stroke = max(0.0, (peak_bottom - float(ys[-1])) * inv_s)
            hp.down_stroke = 0.0
        elif hp.vy_recent > 0.002:
            k = len(ys) - 1
            peak_top = float(ys[-1])
            while k > 0 and (float(ys[k]) - float(ys[k - 1])) * inv_s >= -jitter_tol:
                k -= 1
                peak_top = min(peak_top, float(ys[k]))
            hp.down_stroke = max(0.0, (float(ys[-1]) - peak_top) * inv_s)
            hp.up_stroke = 0.0

        # Peak stroke detector: survives brief deceleration at the top/bottom of a fast gesture
        recent_tail = min(5, len(ys))
        min_tail_y = float(np.min(ys[-recent_tail:]))
        max_tail_y = float(np.max(ys[-recent_tail:]))
        tail_start_idx = max(1, len(ys) - recent_tail)
        prior_ys = ys[:tail_start_idx]
        if len(prior_ys) >= 1:
            # Upward peak: started lower (larger Y) before tail, ended near min_tail_y without dropping back
            rise = (float(np.max(prior_ys)) - min_tail_y) * inv_s
            drop_after_peak = (float(ys[-1]) - min_tail_y) * inv_s
            if rise > 0.0 and drop_after_peak <= 0.05:
                hp.peak_up_stroke = float(rise)

            # Downward peak: started higher (smaller Y) before tail, ended near max_tail_y without bouncing back
            fall = (max_tail_y - float(np.min(prior_ys))) * inv_s
            rise_after_peak = (max_tail_y - float(ys[-1])) * inv_s
            if fall > 0.0 and rise_after_peak <= 0.05:
                hp.peak_down_stroke = float(fall)

        # 3-checkpoint trajectory summary: START -> MIDDLE -> END
        if len(snaps) >= _MIN_TRAJECTORY_FRAMES:
            seg_s, seg_m, seg_e = _split_three_stages(snaps)
            st_s = _summarize_stage(seg_s)
            st_m = _summarize_stage(seg_m)
            st_e = _summarize_stage(seg_e)
            hp.ckpt = _HandCheckpoints(
                n_frames=len(snaps),
                start=st_s,
                middle=st_m,
                end=st_e,
                dx_start_to_mid=float(st_m.palm_xy[0] - st_s.palm_xy[0]) * inv_s,
                dx_mid_to_end=float(st_e.palm_xy[0] - st_m.palm_xy[0]) * inv_s,
                dx_total=float(st_e.palm_xy[0] - st_s.palm_xy[0]) * inv_s,
                dy_start_to_mid=float(st_m.palm_xy[1] - st_s.palm_xy[1]) * inv_s,
                dy_mid_to_end=float(st_e.palm_xy[1] - st_m.palm_xy[1]) * inv_s,
                dy_total=float(st_e.palm_xy[1] - st_s.palm_xy[1]) * inv_s,
                min_forehead_any=min(st_s.d_forehead, st_m.d_forehead, st_e.d_forehead),
                min_mouth_any=min(st_s.d_mouth, st_m.d_mouth, st_e.d_mouth),
                min_chin_any=min(st_s.d_chin, st_m.d_chin, st_e.d_chin),
                min_ear_any=min(st_s.d_ear, st_m.d_ear, st_e.d_ear),
                min_face_any=min(st_s.d_min, st_m.d_min, st_e.d_min),
            )

    def _build_dual_checkpoints(self) -> Optional[_DualCheckpoints]:
        dual = [
            s
            for s in self._history
            if s.left is not None and s.right is not None and s.hand_sep_norm is not None and s.contact_d_norm is not None
        ]
        if len(dual) < _MIN_TRAJECTORY_FRAMES:
            return None

        n = len(dual)
        t1 = max(1, n // 3)
        t2 = max(t1 + 1, (2 * n) // 3)
        if t2 >= n:
            t2 = n - 1
        s_seg, m_seg, e_seg = dual[:t1], dual[t1:t2], dual[t2:]

        def _min_chin(seg: List[_MotionSample]) -> float:
            return float(min(min(x.left.d_chin, x.right.d_chin, x.left.d_mouth, x.right.d_mouth) for x in seg if x.left and x.right))

        def _max_chin(seg: List[_MotionSample]) -> float:
            return float(
                min(
                    max(min(x.left.d_chin, x.left.d_mouth), min(x.right.d_chin, x.right.d_mouth))
                    for x in seg
                    if x.left and x.right
                )
            )

        def _avg_y(seg: List[_MotionSample]) -> float:
            return float(np.mean([0.5 * (float(x.left.palm_xy[1]) + float(x.right.palm_xy[1])) for x in seg if x.left and x.right]))

        return _DualCheckpoints(
            n_frames=n,
            sep_start=float(np.mean([float(x.hand_sep_norm) for x in s_seg if x.hand_sep_norm is not None])),
            sep_mid=float(np.mean([float(x.hand_sep_norm) for x in m_seg if x.hand_sep_norm is not None])),
            sep_end=float(np.mean([float(x.hand_sep_norm) for x in e_seg if x.hand_sep_norm is not None])),
            contact_start=float(min(float(x.contact_d_norm) for x in s_seg if x.contact_d_norm is not None)),
            contact_mid=float(min(float(x.contact_d_norm) for x in m_seg if x.contact_d_norm is not None)),
            contact_end=float(min(float(x.contact_d_norm) for x in e_seg if x.contact_d_norm is not None)),
            min_chin_start=_min_chin(s_seg),
            min_chin_mid=_min_chin(m_seg),
            min_chin_end=_min_chin(e_seg),
            max_chin_start=_max_chin(s_seg),
            avg_y_start=_avg_y(s_seg),
            avg_y_mid=_avg_y(m_seg),
            avg_y_end=_avg_y(e_seg),
        )

    def _score_frame(
        self,
        result: FrameTrackingResult,
        profiles: Dict[str, _HandProfile],
        scale_ref: float,
        ts_ms: float,
    ) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        if not profiles:
            return scores

        face = result.face
        head_roll = abs(float(face.non_manual_markers[6])) if face is not None else 0.0
        chin_y = float(face.chin[1]) if face is not None else 0.42
        mouth_y = float(face.mouth[1]) if face is not None else 0.36
        eyes_y = float(face.eyes_center[1]) if face is not None else 0.24
        forehead_y = float(face.forehead[1]) if face is not None else 0.16

        hand_list = list(profiles.values())

        # Determine whether there is a single active hand (second hand absent or resting low & still)
        dom: Optional[_HandProfile] = None
        if len(hand_list) == 1:
            dom = hand_list[0]
        elif len(hand_list) == 2:
            hi_h, lo_h = (
                (hand_list[0], hand_list[1])
                if float(hand_list[0].palm_xy[1]) <= float(hand_list[1].palm_xy[1])
                else (hand_list[1], hand_list[0])
            )
            if (
                float(lo_h.palm_xy[1]) >= max(0.78, float(hi_h.palm_xy[1]) + 0.44 * scale_ref)
                and lo_h.total_path < 0.14
                and lo_h.d_min > 0.75
            ):
                dom = hi_h

        # =====================================================================
        # 1. TWO-HAND SIGNS (strict dual-hand role + 3-checkpoint verification)
        # =====================================================================
        if "Left" in profiles and "Right" in profiles:
            lp = profiles["Left"]
            rp = profiles["Right"]
            dckpt = self._build_dual_checkpoints()
            contact_d = _min_inter_hand_distance(lp.hand, rp.hand, scale_ref)
            dx_norm = abs(float(lp.palm_xy[0] - rp.palm_xy[0])) / scale_ref
            dy_norm = abs(float(lp.palm_xy[1] - rp.palm_xy[1])) / scale_ref

            left_scr, right_scr = (lp, rp) if float(lp.palm_xy[0]) <= float(rp.palm_xy[0]) else (rp, lp)
            outward_arms = (
                float(left_scr.bone_dir_xy[0]) < -0.14
                and float(right_scr.bone_dir_xy[0]) > 0.14
                and float(left_scr.bone_dir_xy[1]) < 0.38
                and float(right_scr.bone_dir_xy[1]) < 0.38
            )

            # -----------------------------------------------------------------
            # HEAT (الحر): Strict asymmetric 2-hand sign!
            #   Hand A -> forehead/brow CONTACT/tight-NEAR (closer to forehead than mouth/chin)
            #   Hand B -> strictly AWAY from face contact in front of chest (lower than Hand A)
            # -----------------------------------------------------------------
            if face is not None:
                for face_h, chest_h in ((lp, rp), (rp, lp)):
                    if face_h.ckpt is None or chest_h.ckpt is None:
                        continue
                    fh_now = min(face_h.d_forehead, face_h.d_eyes)
                    fh_ckpt_min = min(
                        min(face_h.ckpt.middle.d_forehead, face_h.ckpt.middle.d_eyes),
                        min(face_h.ckpt.end.d_forehead, face_h.ckpt.end.d_eyes),
                    )
                    lower_face = min(face_h.d_mouth, face_h.d_chin)
                    face_hand_ok = (
                        not face_h.is_fist
                        and face_h.ext_mean >= 0.34
                        and fh_ckpt_min <= 0.34
                        and fh_now <= 0.40
                        and fh_now < lower_face - 0.05
                        and face_h.top_y <= eyes_y + 0.24 * scale_ref
                    )
                    chest_hand_away = (
                        chest_h.d_min >= 0.36
                        and chest_h.ckpt.end.d_min >= 0.34
                        and float(chest_h.palm_xy[1]) > mouth_y + 0.06 * scale_ref
                        and float(chest_h.palm_xy[1]) > float(face_h.palm_xy[1]) + 0.14 * scale_ref
                    )
                    if face_hand_ok and chest_hand_away:
                        prox_s = float(np.clip(1.0 - fh_ckpt_min / 0.40, 0.0, 1.0))
                        motion_bonus = 0.10 if (face_h.horiz_path >= 0.10 or chest_h.total_path >= 0.08) else 0.0
                        sc = float(np.clip(0.58 + 0.32 * prox_s + motion_bonus, 0.0, 1.0))
                        scores["HEAT"] = max(scores.get("HEAT", 0.0), sc)

            # -----------------------------------------------------------------
            # SLEEP (النوم): Both palms pressed together on cheek/ear (CONTACT)
            #   Same side of nose, stationary across START -> MIDDLE -> END
            # -----------------------------------------------------------------
            if face is not None and lp.ckpt is not None and rp.ckpt is not None and dckpt is not None:
                nose_x = float(face.nose[0])
                same_side = (float(lp.palm_xy[0]) - nose_x) * (float(rp.palm_xy[0]) - nose_x) > -0.002
                min_ear_now = min(lp.d_ear, rp.d_ear)
                min_cheek_now = min(min_ear_now, lp.d_chin, rp.d_chin)
                min_mouth_now = min(lp.d_mouth, rp.d_mouth)
                both_non_fist = not lp.is_fist and not rp.is_fist and (lp.is_open or rp.is_open)
                steady_hold = lp.total_path < 0.24 and rp.total_path < 0.24
                if (
                    both_non_fist
                    and same_side
                    and steady_hold
                    and dckpt.contact_end <= 0.48
                    and contact_d <= 0.48
                    and min_cheek_now <= 0.28
                    and min_ear_now <= min_mouth_now + 0.04
                ):
                    prox_s = float(np.clip(1.0 - min_cheek_now / 0.32, 0.0, 1.0))
                    tilt_bonus = 0.12 if head_roll >= 0.12 else 0.0
                    sc = float(np.clip(0.60 + 0.30 * prox_s + tilt_bonus, 0.0, 1.0))
                    scores["SLEEP"] = max(scores.get("SLEEP", 0.0), sc)

            # -----------------------------------------------------------------
            # THANK_YOU (شكراً): 3-Checkpoint progression!
            #   START: both open palms NEAR/CONTACT chin/mouth & close together
            #   MIDDLE -> END: separating outward and/or moving downward away from chin
            # -----------------------------------------------------------------
            if face is not None and lp.ckpt is not None and rp.ckpt is not None and dckpt is not None:
                both_open_all = (
                    lp.is_open
                    and rp.is_open
                    and lp.ckpt.start.open_ratio >= 0.5
                    and rp.ckpt.start.open_ratio >= 0.5
                    and lp.ckpt.end.open_ratio >= 0.5
                    and rp.ckpt.end.open_ratio >= 0.5
                )
                upright_palms = abs(lp.tilt_deg) <= 68.0 and abs(rp.tilt_deg) <= 68.0
                not_sleep = scores.get("SLEEP", 0.0) < 0.50 and head_roll < 0.16
                started_at_chin = dckpt.min_chin_start <= 0.46 and dckpt.max_chin_start <= 0.68
                started_close = dckpt.sep_start <= 1.05 or dckpt.contact_start <= 0.78
                sep_growth = dckpt.sep_end - dckpt.sep_start
                chin_departure = dckpt.min_chin_end - dckpt.min_chin_start
                y_drop = (dckpt.avg_y_end - dckpt.avg_y_start) / max(scale_ref, 0.16)
                moved_outward = (sep_growth >= 0.11) or (chin_departure >= 0.08 and y_drop >= 0.06)

                if (
                    both_open_all
                    and upright_palms
                    and not outward_arms
                    and not_sleep
                    and started_at_chin
                    and started_close
                    and moved_outward
                    and float(lp.palm_xy[1]) > forehead_y + 0.25 * scale_ref
                    and float(rp.palm_xy[1]) > forehead_y + 0.25 * scale_ref
                ):
                    prog_s = float(np.clip((sep_growth + max(0.0, chin_departure) + max(0.0, y_drop)) / 0.55, 0.0, 1.0))
                    start_s = float(np.clip(1.0 - dckpt.min_chin_start / 0.52, 0.0, 1.0))
                    sc = float(np.clip(0.58 + 0.24 * prog_s + 0.18 * start_s, 0.0, 1.0))
                    scores["THANK_YOU"] = max(scores.get("THANK_YOU", 0.0), sc)

            # -----------------------------------------------------------------
            # COLD (البرد): Both hands AWAY from face contact, arms crossed hugging chest/shoulders
            #   OR two closed fists shivering horizontally on chest
            # -----------------------------------------------------------------
            both_not_touching_face = lp.d_min >= 0.28 and rp.d_min >= 0.28
            below_eyes = float(lp.palm_xy[1]) > eyes_y + 0.05 * scale_ref and float(rp.palm_xy[1]) > eyes_y + 0.05 * scale_ref
            if both_not_touching_face and below_eyes and lp.ckpt is not None and rp.ckpt is not None:
                if outward_arms and dy_norm < 0.65 and 0.14 <= dx_norm <= 2.40:
                    ls_ckpt = lp.ckpt if left_scr is lp else rp.ckpt
                    rs_ckpt = rp.ckpt if right_scr is rp else lp.ckpt
                    consistent_cross = (
                        ls_ckpt.middle.outward_x < -0.10
                        and rs_ckpt.middle.outward_x > 0.10
                        and ls_ckpt.end.outward_x < -0.12
                        and rs_ckpt.end.outward_x > 0.12
                    )
                    if consistent_cross:
                        out_mag = (-float(left_scr.bone_dir_xy[0]) + float(right_scr.bone_dir_xy[0])) * 0.5
                        shiver_bonus = 0.10 if (lp.x_reversals + rp.x_reversals + lp.tip_x_reversals + rp.tip_x_reversals) >= 2 else 0.0
                        sc = float(np.clip(0.60 + 0.34 * out_mag + shiver_bonus, 0.0, 1.0))
                        scores["COLD"] = max(scores.get("COLD", 0.0), sc)
                elif (
                    lp.is_curled
                    and rp.is_curled
                    and dx_norm >= 0.42
                    and dy_norm < 0.48
                    and (lp.x_reversals + rp.x_reversals + lp.tip_x_reversals + rp.tip_x_reversals) >= 2
                ):
                    scores["COLD"] = max(scores.get("COLD", 0.0), 0.72)

            # -----------------------------------------------------------------
            # HELP (المساعدة): Asymmetric 2-hand sign (FIST resting ABOVE FLAT/OPEN PALM)
            #   Handles foreshortened edge-on horizontal bottom palm cleanly!
            # -----------------------------------------------------------------
            both_away_torso = lp.d_min >= 0.32 and rp.d_min >= 0.32
            if both_away_torso and lp.ckpt is not None and rp.ckpt is not None:
                for fist_p, palm_p in ((lp, rp), (rp, lp)):
                    if fist_p.ckpt is None or palm_p.ckpt is None:
                        continue
                    palm_flat_or_open = (
                        palm_p.is_open
                        or (abs(palm_p.tilt_deg) >= 38.0 and not palm_p.is_fist)
                        or (abs(palm_p.tilt_deg) >= 50.0 and palm_p.ext_mean >= 0.32)
                    )
                    not_two_vertical_fists = not (palm_p.is_fist and abs(palm_p.tilt_deg) < 42.0)
                    roles_consistent = (
                        fist_p.is_curled
                        and palm_flat_or_open
                        and not_two_vertical_fists
                        and fist_p.ckpt.middle.curled_ratio >= 0.5
                        and fist_p.ckpt.end.curled_ratio >= 0.5
                        and (palm_p.ckpt.middle.open_ratio >= 0.4 or palm_p.ckpt.middle.tilt_abs >= 36.0)
                    )
                    if roles_consistent:
                        fist_above = float(fist_p.palm_xy[1]) <= float(palm_p.palm_xy[1]) + 0.26 * scale_ref
                        if fist_above and contact_d < 0.78 and dx_norm < 0.90:
                            prox_s = float(np.clip(1.0 - contact_d / 0.84, 0.0, 1.0))
                            up_bonus = 0.10 if (fist_p.up_stroke + palm_p.up_stroke) >= 0.14 else 0.0
                            fist_q = max(fist_p.fist_score, 0.62) if fist_p.is_curled else 0.0
                            palm_q = max(palm_p.open_score, 0.65)
                            sc = float(np.clip(0.32 * fist_q + 0.28 * palm_q + 0.34 * prox_s + up_bonus, 0.0, 1.0))
                            scores["HELP"] = max(scores.get("HELP", 0.0), sc)

            # -----------------------------------------------------------------
            # BATHROOM (الحمام - 2-hand form): Both curled hands/fists close in chest space
            #   Strictly AWAY from face, NOT crossed, NOT sweeping downward, NOT HELP
            # -----------------------------------------------------------------
            avg_down_fists = 0.5 * (max(lp.down_stroke, lp.peak_down_stroke) + max(rp.down_stroke, rp.peak_down_stroke))
            sweeping_down = lp.vy_recent > 0.012 and rp.vy_recent > 0.012 and avg_down_fists >= 0.15
            if (
                both_away_torso
                and lp.is_curled
                and rp.is_curled
                and not lp.is_open
                and not rp.is_open
                and not outward_arms
                and not sweeping_down
                and scores.get("HELP", 0.0) < 0.52
                and lp.ckpt is not None
                and rp.ckpt is not None
                and lp.ckpt.middle.curled_ratio >= 0.5
                and rp.ckpt.middle.curled_ratio >= 0.5
                and lp.ckpt.end.curled_ratio >= 0.5
                and rp.ckpt.end.curled_ratio >= 0.5
            ):
                below_nose = float(lp.palm_xy[1]) > eyes_y + 0.14 * scale_ref and float(rp.palm_xy[1]) > eyes_y + 0.14 * scale_ref
                if below_nose and contact_d < 0.62 and dy_norm < 0.42:
                    prox_s = float(np.clip(1.0 - contact_d / 0.68, 0.0, 1.0))
                    f_l = max(lp.fist_score, 0.60)
                    f_r = max(rp.fist_score, 0.60)
                    sc = float(np.clip(0.32 * f_l + 0.32 * f_r + 0.36 * prox_s, 0.0, 1.0))
                    scores["BATHROOM"] = max(scores.get("BATHROOM", 0.0), sc)

            # -----------------------------------------------------------------
            # STANDING (الوقوف) & SITTING (الجلوس):
            #   BOTH hands away from face contact, in torso band,
            #   verified synchronized vertical trajectory (survives deceleration via peak_stroke + latch!)
            # -----------------------------------------------------------------
            in_torso = (
                both_away_torso
                and float(lp.palm_xy[1]) > chin_y - 0.14 * scale_ref
                and float(rp.palm_xy[1]) > chin_y - 0.14 * scale_ref
                and float(lp.palm_xy[1]) < 0.95
                and float(rp.palm_xy[1]) < 0.95
            )
            if in_torso and not outward_arms and lp.ckpt is not None and rp.ckpt is not None:
                l_flat = lp.is_open or lp.ext_mean >= 0.36 or abs(lp.tilt_deg) >= 42.0
                r_flat = rp.is_open or rp.ext_mean >= 0.36 or abs(rp.tilt_deg) >= 42.0
                eff_up_l = max(lp.up_stroke, lp.peak_up_stroke)
                eff_up_r = max(rp.up_stroke, rp.peak_up_stroke)
                if l_flat and r_flat:
                    ckpt_up = (
                        (lp.ckpt.dy_mid_to_end < -0.02 or lp.ckpt.dy_total < -0.08)
                        and (rp.ckpt.dy_mid_to_end < -0.02 or rp.ckpt.dy_total < -0.08)
                    )
                    sync_up = (
                        eff_up_l >= 0.14
                        and eff_up_r >= 0.14
                        and lp.vy_recent <= 0.006
                        and rp.vy_recent <= 0.006
                        and abs(eff_up_l - eff_up_r) <= 0.48
                        and ckpt_up
                    )
                    if sync_up:
                        mag = float(np.clip(((eff_up_l + eff_up_r) * 0.5 - 0.12) / 0.36, 0.0, 1.0))
                        scores["STANDING"] = max(scores.get("STANDING", 0.0), float(np.clip(0.64 + 0.36 * mag, 0.0, 1.0)))

                recently_did_other = (ts_ms - self._last_non_sit_sign_ts_ms) < 420.0 and self._active_sign not in (
                    None,
                    "SITTING",
                )
                not_from_chin = dckpt is None or dckpt.min_chin_start > 0.38
                eff_dn_l = max(lp.down_stroke, lp.peak_down_stroke)
                eff_dn_r = max(rp.down_stroke, rp.peak_down_stroke)
                if not recently_did_other and not_from_chin and scores.get("THANK_YOU", 0.0) < 0.50:
                    ckpt_down = (
                        (lp.ckpt.dy_mid_to_end > 0.02 or lp.ckpt.dy_total > 0.08)
                        and (rp.ckpt.dy_mid_to_end > 0.02 or rp.ckpt.dy_total > 0.08)
                    )
                    sync_down = (
                        eff_dn_l >= 0.14
                        and eff_dn_r >= 0.14
                        and lp.vy_recent >= -0.006
                        and rp.vy_recent >= -0.006
                        and abs(eff_dn_l - eff_dn_r) <= 0.48
                        and ckpt_down
                    )
                    if sync_down:
                        mag = float(np.clip(((eff_dn_l + eff_dn_r) * 0.5 - 0.12) / 0.36, 0.0, 1.0))
                        scores["SITTING"] = max(scores.get("SITTING", 0.0), float(np.clip(0.64 + 0.36 * mag, 0.0, 1.0)))

        # =====================================================================
        # 2. SINGLE-HAND SIGNS (strict zone + proximity tier + 3-checkpoint)
        # =====================================================================
        if dom is not None and dom.ckpt is not None:
            ck = dom.ckpt

            # -----------------------------------------------------------------
            # WATER (الماء): 1-hand L-shape in CONTACT / tight NEAR at cheek/chin/mouth
            #   Must be strictly closer to lower face than forehead!
            # -----------------------------------------------------------------
            if face is not None and dom.is_water_l and ck.middle.water_ratio >= 0.5 and ck.end.water_ratio >= 0.5:
                lower_prox = min(dom.d_chin, dom.d_ear, dom.d_mouth)
                ckpt_lower = min(ck.min_chin_any, ck.min_ear_any, ck.min_mouth_any)
                if ckpt_lower <= 0.28 and lower_prox <= 0.34 and lower_prox < dom.d_forehead - 0.06:
                    prox_s = float(np.clip(1.0 - ckpt_lower / 0.34, 0.0, 1.0))
                    scores["WATER"] = max(scores.get("WATER", 0.0), float(0.45 * dom.water_score + 0.55 * prox_s))

            # -----------------------------------------------------------------
            # FOOD (الأكل): 1-hand bunched fingertips reaching CONTACT/tight-NEAR at mouth
            #   Must be strictly closer to mouth/chin than forehead!
            # -----------------------------------------------------------------
            if face is not None and dom.is_food_pinch and ck.middle.food_ratio >= 0.5 and ck.end.food_ratio >= 0.5:
                mouth_prox = min(dom.d_mouth, dom.d_chin)
                ckpt_mouth = min(ck.min_mouth_any, ck.min_chin_any)
                if ckpt_mouth <= 0.26 and mouth_prox <= 0.32 and dom.d_mouth < dom.d_forehead - 0.08:
                    prox_s = float(np.clip(1.0 - ckpt_mouth / 0.32, 0.0, 1.0))
                    approach_bonus = 0.08 if (ck.start.d_mouth > ck.end.d_mouth + 0.04 or dom.total_path >= 0.08) else 0.0
                    sc = float(np.clip(0.44 * dom.food_score + 0.50 * prox_s + approach_bonus, 0.0, 1.0))
                    scores["FOOD"] = max(scores.get("FOOD", 0.0), sc)

            # -----------------------------------------------------------------
            # SLEEP (occluded 1-hand fallback): ONLY with strong head tilt + tight ear/cheek CONTACT
            # -----------------------------------------------------------------
            if (
                face is not None
                and (dom.is_open or dom.ext_mean >= 0.48)
                and not dom.is_food_pinch
                and not dom.is_water_l
                and head_roll >= 0.18
                and dom.total_path < 0.22
            ):
                cheek_prox = min(dom.d_ear, dom.d_chin)
                if cheek_prox <= CONTACT_THRESHOLD and cheek_prox <= dom.d_forehead - 0.05:
                    prox_s = float(np.clip(1.0 - cheek_prox / 0.28, 0.0, 1.0))
                    tilt_s = float(np.clip((head_roll - 0.14) / 0.22, 0.0, 1.0))
                    sc = float(np.clip(0.54 * prox_s + 0.46 * tilt_s, 0.0, 1.0))
                    scores["SLEEP"] = max(scores.get("SLEEP", 0.0), sc)

            # -----------------------------------------------------------------
            # NEUTRAL-SPACE 1-HAND SIGNS (HELLO, STOP, BATHROOM-1H):
            #   Strictly blocked when hand is in face CONTACT!
            # -----------------------------------------------------------------
            not_face_contact = (
                dom.proximity_tier != "contact"
                and dom.d_forehead > 0.36
                and dom.d_eyes > 0.34
                and dom.d_mouth > 0.28
            )
            not_sleeping = scores.get("SLEEP", 0.0) < 0.50 and not (head_roll >= 0.16 and min(dom.d_ear, dom.d_chin) < 0.36)

            if (
                dom.is_open
                and dom.pinch_mean3 >= 0.40
                and not_face_contact
                and not_sleeping
                and ck.start.open_ratio >= 0.5
                and ck.middle.open_ratio >= 0.5
                and ck.end.open_ratio >= 0.5
            ):
                # Detect BOTH palm-translation waving AND wrist-pivoted fingertip/tilt waving!
                palm_wave = (
                    (dom.x_reversals >= 1 and dom.x_span >= 0.13 and dom.horiz_path >= 1.10 * dom.vert_path)
                    or (dom.horiz_path >= 0.24 and dom.horiz_path >= 1.25 * dom.vert_path)
                )
                tip_or_tilt_wave = (
                    (dom.tip_x_reversals >= 1 and dom.tip_x_span >= 0.12 and dom.tip_horiz_path >= 1.15 * max(dom.vert_path, 0.04))
                    or (dom.tilt_reversals >= 1 and dom.tilt_span >= 22.0 and dom.tip_x_span >= 0.08)
                )
                is_waving = palm_wave or tip_or_tilt_wave

                if is_waving and abs(dom.tilt_deg) <= 105.0:
                    wave_energy = max(
                        (dom.horiz_path - 0.14) / 0.40 + 0.18 * min(dom.x_reversals, 3),
                        (dom.tip_horiz_path - 0.14) / 0.42 + 0.18 * min(dom.tip_x_reversals, 3),
                        (dom.tilt_span - 16.0) / 38.0 + 0.20 * min(dom.tilt_reversals, 3),
                    )
                    wave_s = float(np.clip(wave_energy, 0.48, 1.0))
                    scores["HELLO"] = max(
                        scores.get("HELLO", 0.0),
                        float(np.clip(0.40 * dom.open_score + 0.60 * wave_s, 0.0, 1.0)),
                    )
                elif (
                    abs(dom.tilt_deg) <= 38.0
                    and ck.middle.tilt_abs <= 42.0
                    and dom.horiz_path < 0.18
                    and dom.vert_path < 0.18
                    and dom.tip_x_span < 0.12
                    and dom.tilt_span < 20.0
                    and dom.x_reversals == 0
                    and dom.tip_x_reversals == 0
                ):
                    still_s = float(np.clip(1.0 - max(dom.horiz_path, dom.vert_path, dom.tip_x_span) / 0.20, 0.0, 1.0))
                    upright_s = float(np.clip(1.0 - abs(dom.tilt_deg) / 44.0, 0.0, 1.0))
                    nz_bonus = 0.08 if abs(float(dom.palm_normal_3d[2])) >= 0.32 else 0.0
                    sc = float(np.clip(0.42 * dom.open_score + 0.36 * still_s + 0.22 * upright_s + nz_bonus, 0.0, 1.0))
                    scores["STOP"] = max(scores.get("STOP", 0.0), sc)

            if (
                dom.is_curled
                and not dom.is_open
                and dom.d_min >= 0.38
                and ck.middle.curled_ratio >= 0.5
                and ck.end.curled_ratio >= 0.5
                and (
                    (dom.x_reversals >= 1 and dom.horiz_path >= 0.18)
                    or (dom.tip_x_reversals >= 1 and dom.tip_horiz_path >= 0.20)
                    or (dom.tilt_reversals >= 1 and dom.tilt_span >= 22.0)
                )
            ):
                shake_energy = max(
                    dom.horiz_path / 0.40 + 0.15 * min(dom.x_reversals, 3),
                    dom.tip_horiz_path / 0.42 + 0.15 * min(dom.tip_x_reversals, 3),
                    dom.tilt_span / 45.0 + 0.18 * min(dom.tilt_reversals, 3),
                )
                shake_s = float(np.clip(shake_energy, 0.48, 1.0))
                fist_q = max(dom.fist_score, 0.60)
                scores["BATHROOM"] = max(
                    scores.get("BATHROOM", 0.0),
                    float(np.clip(0.42 * fist_q + 0.58 * shake_s, 0.0, 1.0)),
                )

        # =====================================================================
        # 3. PERSONAL FEW-SHOT PROTOTYPES (strict hand-count & high-similarity guard)
        # =====================================================================
        if self._prototypes:
            emb = self.build_window_embedding()
            if emb is not None:
                cur_has_l = emb[0] > 0.02
                cur_has_r = emb[10] > 0.02
                for lbl, proto_list in self._prototypes.items():
                    if not proto_list:
                        continue
                    compatible_sims = [
                        float(np.dot(emb, p))
                        for p in proto_list
                        if (p[0] > 0.02) == cur_has_l and (p[10] > 0.02) == cur_has_r
                    ]
                    if not compatible_sims:
                        continue
                    best_sim = max(compatible_sims)
                    if best_sim >= 0.88:
                        proto_score = float(np.clip((best_sim - 0.84) / 0.14, 0.0, 1.0))
                        geom = scores.get(lbl, 0.0)
                        scores[lbl] = max(geom, float(np.clip(0.35 * geom + 0.72 * proto_score, 0.0, 1.0)))

        return scores

    def update(self, result: FrameTrackingResult) -> LiveSignState:
        """Processes one `FrameTrackingResult` and returns the smoothed active sign state."""
        ts_ms = float(result.timestamp_ms)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 16.6
        self._last_ts_ms = ts_ms

        profiles: Dict[str, _HandProfile] = {}
        if result.left_hand is not None:
            profiles["Left"] = _build_hand_profile("Left", result.left_hand, result.left_face_relation)
        if result.right_hand is not None:
            profiles["Right"] = _build_hand_profile("Right", result.right_hand, result.right_face_relation)

        max_palm = max((hp.palm_size for hp in profiles.values()), default=0.11)
        if result.face is not None and result.face.face_scale > 0.06:
            scale_ref = max(float(result.face.face_scale), 0.16)
        else:
            scale_ref = max(2.2 * max_palm, 0.20)

        hand_sep: Optional[float] = None
        contact_d_norm: Optional[float] = None
        if "Left" in profiles and "Right" in profiles:
            hand_sep = float(np.linalg.norm(profiles["Left"].palm_xy - profiles["Right"].palm_xy)) / scale_ref
            contact_d_norm = _min_inter_hand_distance(profiles["Left"].hand, profiles["Right"].hand, scale_ref)

        min_chin = min(
            (min(hp.d_chin, hp.d_mouth) for hp in profiles.values()),
            default=4.0,
        )
        head_roll_signed = float(result.face.non_manual_markers[6]) if result.face is not None else 0.0

        self._history.append(
            _MotionSample(
                ts_ms=ts_ms,
                left=_to_snap(profiles["Left"]) if "Left" in profiles else None,
                right=_to_snap(profiles["Right"]) if "Right" in profiles else None,
                hand_sep_norm=hand_sep,
                contact_d_norm=contact_d_norm,
                min_chin_dist=min_chin,
                head_roll=abs(head_roll_signed),
            )
        )
        while len(self._history) > 2 and (ts_ms - self._history[0].ts_ms) > self.window_ms:
            self._history.popleft()

        for hp in profiles.values():
            self._populate_stroke_and_checkpoints(hp, scale_ref)

        if profiles:
            self._embed_history.append(self._frame_pose_descriptor(profiles, head_roll_signed, scale_ref))
        else:
            self._embed_history.clear()

        raw_scores = self._score_frame(result, profiles, scale_ref, ts_ms)

        # Short peak latch for fast dynamic impulse signs so deceleration does not cancel confirmation
        for lbl in _DYNAMIC_LATCH_LABELS:
            cur_sc = raw_scores.get(lbl, 0.0)
            if cur_sc >= 0.62:
                prev_sc, _ = self._dynamic_latch.get(lbl, (0.0, 0.0))
                self._dynamic_latch[lbl] = (max(cur_sc, prev_sc * 0.96), ts_ms + _DYNAMIC_LATCH_MS)
            elif lbl in self._dynamic_latch:
                latched_sc, until_ms = self._dynamic_latch[lbl]
                if ts_ms <= until_ms and len(profiles) == 2:
                    raw_scores[lbl] = max(cur_sc, latched_sc * 0.94)
                else:
                    self._dynamic_latch.pop(lbl, None)

        # Fast-attack / responsive-decay EMA smoothing
        all_keys = set(self._ema_scores.keys()) | set(raw_scores.keys())
        for k in list(all_keys):
            raw_v = raw_scores.get(k, 0.0)
            prev_v = self._ema_scores.get(k, 0.0)
            alpha = 0.68 if raw_v >= prev_v else 0.35
            new_v = alpha * raw_v + (1.0 - alpha) * prev_v
            if new_v < 0.02:
                self._ema_scores.pop(k, None)
            else:
                self._ema_scores[k] = new_v

        ranked = sorted(self._ema_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_candidates = [(k, float(v)) for k, v in ranked[:3]]
        top_label = ranked[0][0] if ranked else None
        top_conf = float(ranked[0][1]) if ranked else 0.0

        # Temporal confirmation hysteresis
        if top_label is not None and top_conf >= self.min_confidence:
            if (
                self._active_sign is not None
                and top_label != self._active_sign
                and self._ema_scores.get(self._active_sign, 0.0) + self.switch_margin > top_conf
            ):
                top_label = self._active_sign
                top_conf = float(self._ema_scores[self._active_sign])

            if top_label == self._candidate:
                self._candidate_streak += 1
            else:
                self._candidate = top_label
                self._candidate_streak = 1

            progress = float(min(1.0, self._candidate_streak / float(self.confirm_frames)))
            if self._candidate_streak >= self.confirm_frames:
                self._active_sign = top_label
                self._active_conf = top_conf
                self._last_active_ts_ms = ts_ms
                if top_label not in ("SITTING", "STOP"):
                    self._last_non_sit_sign_ts_ms = ts_ms
        else:
            self._candidate = None
            self._candidate_streak = 0
            progress = 0.0

        is_holding_last = False
        if self._active_sign is not None:
            elapsed_since_active = ts_ms - self._last_active_ts_ms
            if elapsed_since_active > self.hold_ms:
                self._active_sign = None
                self._active_conf = 0.0
            elif self._candidate != self._active_sign:
                is_holding_last = True

        return LiveSignState(
            active_sign=self._active_sign,
            confidence=self._active_conf if self._active_sign is not None else 0.0,
            candidate_sign=self._candidate,
            candidate_confidence=top_conf if self._candidate is not None else 0.0,
            candidate_progress=progress,
            is_holding_last=is_holding_last,
            scores=dict(self._ema_scores),
            top_candidates=top_candidates,
        )
