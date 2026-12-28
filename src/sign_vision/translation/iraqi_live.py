"""Real-time rule and prototype recognizer for the 12 Iraqi Sign Language gestures."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple, Union
import numpy as np

from sign_vision.schema import FrameTrackingResult, HandFaceRelation, SingleHandData

# Face zone indices: forehead, eyes, nose, mouth, chin, ear
_Z_FOREHEAD = 0
_Z_EYES = 1
_Z_NOSE = 2
_Z_MOUTH = 3
_Z_CHIN = 4
_Z_EAR = 5

_CONTACT_LM_IDS = (0, 4, 5, 8, 9, 12, 17)
_PROTOTYPE_EMBED_DIM = 44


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
class _MotionSample:
    ts_ms: float
    left_palm: Optional[np.ndarray]
    right_palm: Optional[np.ndarray]
    hand_sep_norm: Optional[float]
    min_chin_dist: float


@dataclass(slots=True)
class _HandProfile:
    side: str
    hand: SingleHandData
    rel: Optional[HandFaceRelation]
    palm_xy: np.ndarray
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
    up_stroke: float = 0.0
    down_stroke: float = 0.0
    vy_recent: float = 0.0
    horiz_path: float = 0.0
    vert_path: float = 0.0
    x_span: float = 0.0
    x_reversals: int = 0
    total_path: float = 0.0


def _zone_dist(rel: Optional[HandFaceRelation], zone_idx: int) -> float:
    if rel is None or rel.zone_distances is None or len(rel.zone_distances) <= zone_idx:
        return 4.0
    return float(rel.zone_distances[zone_idx])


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
    bone_vec = (raw[9, :2] - raw[0, :2]).astype(np.float32)
    palm_size = float(np.linalg.norm(bone_vec))
    bone_dir = bone_vec / max(palm_size, 1e-5)

    curls = hand.finger_curls if hand.finger_curls is not None else np.zeros(5, dtype=np.float32)
    pinches = hand.pinch_distances if (hand.pinch_distances is not None and len(hand.pinch_distances) >= 4) else np.full(4, 0.55, dtype=np.float32)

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

    idx_ext = max(float(curls[1]), float(ext_4[0]))
    others_2d = float(np.mean(curls[2:5]))
    others_3d = float(np.mean(ext_4[1:4]))
    water_ok = (
        idx_ext >= 0.52
        and others_2d <= 0.44
        and float(np.max(curls[2:5])) <= 0.56
        and others_3d <= 0.58
        and float(pinches[0]) >= 0.20
    )
    water_score = (
        float(np.clip(0.45 * idx_ext + 0.20 * max(thumb_ext, 0.5) + 0.35 * (1.0 - others_2d), 0.0, 1.0))
        if water_ok
        else 0.0
    )

    # Bunched fingertips converging toward the thumb tip.
    food_ok = (
        not water_ok
        and float(pinches[0]) <= 0.40
        and pinch_mean3 <= 0.44
        and pinch_mean4 <= 0.46
        and (not fist_ok or float(pinches[0]) <= 0.24)
    )
    food_score = float(np.clip((0.48 - pinch_mean3) / 0.26, 0.0, 1.0)) if food_ok else 0.0

    return _HandProfile(
        side=side,
        hand=hand,
        rel=rel,
        palm_xy=palm_xy,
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
        is_water_l=water_ok,
        water_score=water_score,
        is_food_pinch=food_ok,
        food_score=food_score,
        d_forehead=_zone_dist(rel, _Z_FOREHEAD),
        d_eyes=_zone_dist(rel, _Z_EYES),
        d_nose=_zone_dist(rel, _Z_NOSE),
        d_mouth=_zone_dist(rel, _Z_MOUTH),
        d_chin=_zone_dist(rel, _Z_CHIN),
        d_ear=_zone_dist(rel, _Z_EAR),
        d_min=float(rel.closest_distance) if rel is not None else 4.0,
    )


def _min_inter_hand_distance(left: SingleHandData, right: SingleHandData, scale_ref: float) -> float:
    """Minimum pairwise 2D distance between key anatomical contact points of Left & Right hands."""
    pts_l = left.raw_landmarks[list(_CONTACT_LM_IDS), :2]
    pts_r = right.raw_landmarks[list(_CONTACT_LM_IDS), :2]
    diff = pts_l[:, np.newaxis, :] - pts_r[np.newaxis, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    return float(np.min(dists)) / max(scale_ref, 0.12)


class IraqiSignRecognizer:
    """Real-time recognizer for the 12 Iraqi signs with optional personal templates."""

    def __init__(
        self,
        *,
        window_ms: float = 780.0,
        confirm_frames: int = 3,
        min_confidence: float = 0.50,
        hold_ms: float = 2400.0,
        switch_margin: float = 0.05,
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

    def _populate_stroke_metrics(self, hp: _HandProfile, scale_ref: float) -> None:
        pts: List[np.ndarray] = []
        for s in self._history:
            p = s.left_palm if hp.side == "Left" else s.right_palm
            if p is not None:
                pts.append(p)

        if len(pts) < 3:
            return

        inv_s = 1.0 / max(scale_ref, 0.16)
        arr = np.stack(pts, axis=0)
        xs = arr[:, 0]
        ys = arr[:, 1]

        diffs = np.diff(arr, axis=0)
        dx_steps = diffs[:, 0] * inv_s
        dy_steps = diffs[:, 1] * inv_s

        hp.horiz_path = float(np.sum(np.abs(dx_steps)))
        hp.vert_path = float(np.sum(np.abs(dy_steps)))
        hp.total_path = float(np.sum(np.linalg.norm(diffs, axis=1))) * inv_s
        hp.x_span = float(np.max(xs) - np.min(xs)) * inv_s

        if len(dy_steps) >= 2:
            hp.vy_recent = float(0.35 * dy_steps[-2] + 0.65 * dy_steps[-1])
        else:
            hp.vy_recent = float(dy_steps[-1])

        # Walk back to the last vertical turning point so prep motion does not cancel the stroke.
        jitter_tol = 0.012
        if hp.vy_recent < -0.003:
            k = len(ys) - 1
            peak_bottom = float(ys[-1])
            while k > 0 and (float(ys[k - 1]) - float(ys[k])) * inv_s >= -jitter_tol:
                k -= 1
                peak_bottom = max(peak_bottom, float(ys[k]))
            hp.up_stroke = max(0.0, (peak_bottom - float(ys[-1])) * inv_s)
            hp.down_stroke = 0.0
        elif hp.vy_recent > 0.003:
            k = len(ys) - 1
            peak_top = float(ys[-1])
            while k > 0 and (float(ys[k]) - float(ys[k - 1])) * inv_s >= -jitter_tol:
                k -= 1
                peak_top = min(peak_top, float(ys[k]))
            hp.down_stroke = max(0.0, (float(ys[-1]) - peak_top) * inv_s)
            hp.up_stroke = 0.0

        rev_thresh = 0.045
        reversals = 0
        last_dir = 0
        accum = 0.0
        for d in dx_steps:
            accum += float(d)
            if abs(accum) >= rev_thresh:
                cur_dir = 1 if accum > 0 else -1
                if last_dir != 0 and cur_dir != last_dir:
                    reversals += 1
                last_dir = cur_dir
                accum = 0.0
        hp.x_reversals = reversals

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
        chin_y = float(face.chin[1]) if face is not None else 0.40
        eyes_y = float(face.eyes_center[1]) if face is not None else 0.23
        forehead_y = float(face.forehead[1]) if face is not None else 0.15

        hand_list = list(profiles.values())

        # Face-anchored signs: WATER, FOOD, HEAT, SLEEP
        for hp in hand_list:
            if hp.is_water_l:
                face_prox = min(hp.d_chin, hp.d_ear, hp.d_mouth, hp.d_nose)
                if face_prox < 0.85:
                    prox_s = float(np.clip(1.05 - face_prox / 0.88, 0.0, 1.0))
                    scores["WATER"] = max(scores.get("WATER", 0.0), float(0.45 * hp.water_score + 0.55 * prox_s))
                elif face is None and float(hp.palm_xy[1]) < 0.55:
                    scores["WATER"] = max(scores.get("WATER", 0.0), 0.62 * hp.water_score)

            if hp.is_food_pinch:
                mouth_prox = min(hp.d_mouth, hp.d_chin, hp.d_nose * 1.1)
                if mouth_prox < 0.72 and mouth_prox <= hp.d_forehead + 0.05:
                    prox_s = float(np.clip(1.05 - mouth_prox / 0.75, 0.0, 1.0))
                    tap_bonus = 0.08 if hp.total_path >= 0.10 else 0.0
                    sc = float(np.clip(0.44 * hp.food_score + 0.52 * prox_s + tap_bonus, 0.0, 1.0))
                    scores["FOOD"] = max(scores.get("FOOD", 0.0), sc)

            if not hp.is_fist and hp.ext_mean >= 0.36:
                fh_prox = min(hp.d_forehead, hp.d_eyes)
                at_brow_height = hp.top_y <= eyes_y + 0.30 * scale_ref
                if fh_prox < 0.70 and (fh_prox <= min(hp.d_mouth, hp.d_chin) + 0.04 or at_brow_height):
                    prox_s = float(np.clip(1.05 - fh_prox / 0.75, 0.0, 1.0))
                    motion_bonus = 0.12 if hp.horiz_path >= 0.15 else 0.0
                    two_hand_bonus = 0.12 if len(hand_list) == 2 else 0.0
                    sc = float(np.clip(0.42 + 0.46 * prox_s + motion_bonus + two_hand_bonus, 0.0, 1.0))
                    scores["HEAT"] = max(scores.get("HEAT", 0.0), sc)

            if (hp.is_open or hp.ext_mean >= 0.44) and not hp.is_food_pinch:
                cheek_prox = min(hp.d_ear, hp.d_chin, hp.d_eyes * 1.15)
                if head_roll >= 0.11 and cheek_prox < 0.68:
                    prox_s = float(np.clip(1.05 - cheek_prox / 0.72, 0.0, 1.0))
                    tilt_s = float(np.clip((head_roll - 0.09) / 0.24, 0.0, 1.0))
                    sc = float(np.clip(0.52 * prox_s + 0.48 * tilt_s, 0.0, 1.0))
                    scores["SLEEP"] = max(scores.get("SLEEP", 0.0), sc)

        if "Left" in profiles and "Right" in profiles and face is not None:
            lp, rp = profiles["Left"], profiles["Right"]
            contact_d = _min_inter_hand_distance(lp.hand, rp.hand, scale_ref)
            min_ear = min(lp.d_ear, rp.d_ear)
            min_mouth = min(lp.d_mouth, rp.d_mouth)
            nose_x = float(face.nose[0])
            same_side = (float(lp.palm_xy[0]) - nose_x) * (float(rp.palm_xy[0]) - nose_x) > -0.002
            if (lp.is_open or rp.is_open) and contact_d < 0.60 and min_ear < 0.48 and same_side and min_ear <= min_mouth:
                sc = float(np.clip(0.62 + 0.38 * (1.0 - min_ear / 0.50), 0.0, 1.0))
                scores["SLEEP"] = max(scores.get("SLEEP", 0.0), sc)

        # Two-hand signs: COLD, HELP, BATHROOM, THANK_YOU, STANDING, SITTING
        if "Left" in profiles and "Right" in profiles:
            lp = profiles["Left"]
            rp = profiles["Right"]
            contact_d = _min_inter_hand_distance(lp.hand, rp.hand, scale_ref)
            center_d = float(np.linalg.norm(lp.palm_xy - rp.palm_xy)) / scale_ref
            dx_norm = abs(float(lp.palm_xy[0] - rp.palm_xy[0])) / scale_ref
            dy_norm = abs(float(lp.palm_xy[1] - rp.palm_xy[1])) / scale_ref

            left_scr, right_scr = (lp, rp) if float(lp.palm_xy[0]) <= float(rp.palm_xy[0]) else (rp, lp)
            outward_arms = (
                float(left_scr.bone_dir_xy[0]) < -0.20
                and float(right_scr.bone_dir_xy[0]) > 0.20
                and float(left_scr.bone_dir_xy[1]) < 0.30
                and float(right_scr.bone_dir_xy[1]) < 0.30
            )

            below_eyes = float(lp.palm_xy[1]) > eyes_y and float(rp.palm_xy[1]) > eyes_y
            if outward_arms and below_eyes and dy_norm < 0.75 and 0.18 <= dx_norm <= 2.40:
                out_mag = (-float(left_scr.bone_dir_xy[0]) + float(right_scr.bone_dir_xy[0])) * 0.5
                shiver_bonus = 0.10 if (lp.x_reversals + rp.x_reversals) >= 2 else 0.0
                sc = float(np.clip(0.56 + 0.42 * out_mag + shiver_bonus, 0.0, 1.0))
                scores["COLD"] = max(scores.get("COLD", 0.0), sc)
            elif lp.is_fist and rp.is_fist and below_eyes and dx_norm >= 0.65 and dy_norm < 0.45 and (lp.x_reversals + rp.x_reversals) >= 2:
                scores["COLD"] = max(scores.get("COLD", 0.0), 0.72)

            for fist_p, palm_p in ((lp, rp), (rp, lp)):
                palm_flat_or_open = palm_p.is_open or (abs(palm_p.tilt_deg) >= 42.0 and palm_p.ext_mean >= 0.44)
                if fist_p.is_fist and palm_flat_or_open:
                    fist_above = float(fist_p.palm_xy[1]) <= float(palm_p.palm_xy[1]) + 0.28 * scale_ref
                    if fist_above and contact_d < 0.88 and dx_norm < 0.95:
                        prox_s = float(np.clip(1.05 - contact_d / 0.92, 0.0, 1.0))
                        up_bonus = 0.10 if (fist_p.up_stroke + palm_p.up_stroke) >= 0.16 else 0.0
                        sc = float(np.clip(0.32 * fist_p.fist_score + 0.28 * max(palm_p.open_score, 0.65) + 0.36 * prox_s + up_bonus, 0.0, 1.0))
                        scores["HELP"] = max(scores.get("HELP", 0.0), sc)

            avg_down_fists = 0.5 * (lp.down_stroke + rp.down_stroke)
            sweeping_down = lp.vy_recent > 0.015 and rp.vy_recent > 0.015 and avg_down_fists >= 0.16
            if lp.is_fist and rp.is_fist and not outward_arms and not sweeping_down:
                below_nose = float(lp.palm_xy[1]) > eyes_y + 0.15 * scale_ref and float(rp.palm_xy[1]) > eyes_y + 0.15 * scale_ref
                if below_nose and contact_d < 0.48 and dy_norm < 0.45:
                    prox_s = float(np.clip(1.05 - contact_d / 0.52, 0.0, 1.0))
                    sc = float(np.clip(0.32 * lp.fist_score + 0.32 * rp.fist_score + 0.36 * prox_s, 0.0, 1.0))
                    scores["BATHROOM"] = max(scores.get("BATHROOM", 0.0), sc)

            if lp.is_open and rp.is_open and not outward_arms:
                min_chin = min(lp.d_chin, rp.d_chin, lp.d_mouth, rp.d_mouth)
                recent_chin = any(s.min_chin_dist < 0.92 for s in list(self._history)[-18:])
                seps = [s.hand_sep_norm for s in self._history if s.hand_sep_norm is not None]
                sep_growth = (center_d - min(seps[:-1])) if len(seps) >= 3 else 0.0
                avg_down = 0.5 * (lp.down_stroke + rp.down_stroke)
                upright_palms = abs(lp.tilt_deg) <= 68.0 and abs(rp.tilt_deg) <= 68.0
                not_sleep = scores.get("SLEEP", 0.0) < 0.55 and head_roll < 0.16

                if not_sleep and float(lp.palm_xy[1]) > forehead_y + 0.25 * scale_ref:
                    if upright_palms and min_chin < 0.92 and contact_d < 0.92:
                        prox_s = float(np.clip(1.05 - min_chin / 1.0, 0.0, 1.0))
                        close_s = float(np.clip(1.05 - contact_d / 0.95, 0.0, 1.0))
                        sc = float(np.clip(0.42 * prox_s + 0.36 * close_s + 0.22 * min(lp.open_score, rp.open_score), 0.0, 1.0))
                        scores["THANK_YOU"] = max(scores.get("THANK_YOU", 0.0), sc)
                    elif recent_chin and (sep_growth >= 0.14 or avg_down >= 0.14) and min_chin < 1.55:
                        sweep_s = float(np.clip((sep_growth + avg_down) / 0.55, 0.0, 1.0))
                        sc = float(np.clip(0.54 + 0.42 * sweep_s, 0.0, 1.0))
                        scores["THANK_YOU"] = max(scores.get("THANK_YOU", 0.0), sc)

            in_torso = (
                float(lp.palm_xy[1]) > chin_y - 0.18 * scale_ref
                and float(rp.palm_xy[1]) > chin_y - 0.18 * scale_ref
                and float(lp.palm_xy[1]) < 0.93
                and float(rp.palm_xy[1]) < 0.93
            )
            both_horiz = abs(lp.tilt_deg) >= 48.0 and abs(rp.tilt_deg) >= 48.0

            if in_torso and not outward_arms:
                if (lp.is_open or lp.ext_mean >= 0.44) and (rp.is_open or rp.ext_mean >= 0.44):
                    if lp.up_stroke >= 0.16 and rp.up_stroke >= 0.16 and lp.vy_recent < -0.004 and rp.vy_recent < -0.004:
                        mag = float(np.clip(((lp.up_stroke + rp.up_stroke) * 0.5 - 0.14) / 0.40, 0.0, 1.0))
                        scores["STANDING"] = max(scores.get("STANDING", 0.0), float(np.clip(0.60 + 0.40 * mag, 0.0, 1.0)))
                    elif both_horiz and lp.is_open and rp.is_open and dy_norm >= 0.26 and dx_norm <= 1.05 and lp.vy_recent <= 0.010 and rp.vy_recent <= 0.010:
                        scores["STANDING"] = max(scores.get("STANDING", 0.0), 0.72)

                recently_did_other = (ts_ms - self._last_non_sit_sign_ts_ms) < 480.0 and self._active_sign not in (None, "SITTING")
                if not recently_did_other:
                    sync_down = (
                        lp.down_stroke >= 0.17
                        and rp.down_stroke >= 0.17
                        and lp.vy_recent > 0.005
                        and rp.vy_recent > 0.005
                        and abs(lp.down_stroke - rp.down_stroke) <= 0.45
                    )
                    if sync_down and scores.get("THANK_YOU", 0.0) < 0.62:
                        mag = float(np.clip(((lp.down_stroke + rp.down_stroke) * 0.5 - 0.14) / 0.40, 0.0, 1.0))
                        scores["SITTING"] = max(scores.get("SITTING", 0.0), float(np.clip(0.60 + 0.40 * mag, 0.0, 1.0)))
                    elif both_horiz and (lp.curl_4_mean <= 0.48 and rp.curl_4_mean <= 0.48) and dy_norm >= 0.26 and dx_norm <= 1.05:
                        scores["SITTING"] = max(scores.get("SITTING", 0.0), 0.72)

        # Single-hand signs (also active when the other hand rests low in frame)
        dom: Optional[_HandProfile] = None
        if len(hand_list) == 1:
            dom = hand_list[0]
        elif len(hand_list) == 2:
            hi_h, lo_h = (hand_list[0], hand_list[1]) if float(hand_list[0].palm_xy[1]) <= float(hand_list[1].palm_xy[1]) else (hand_list[1], hand_list[0])
            if float(lo_h.palm_xy[1]) >= max(0.76, float(hi_h.palm_xy[1]) + 0.42 * scale_ref) and lo_h.total_path < 0.16:
                dom = hi_h

        if dom is not None:
            not_at_forehead = dom.d_forehead > 0.36
            not_sleeping = not (head_roll >= 0.12 and min(dom.d_ear, dom.d_chin) < 0.45)

            if dom.is_open and dom.pinch_mean3 >= 0.44 and not_sleeping:
                recent_chin_1h = any(s.min_chin_dist < 0.36 for s in list(self._history)[-14:])
                if recent_chin_1h and dom.down_stroke >= 0.18 and dom.vy_recent > 0.004:
                    scores["THANK_YOU"] = max(scores.get("THANK_YOU", 0.0), float(np.clip(0.58 + 0.38 * dom.down_stroke, 0.0, 1.0)))

            if dom.is_open and dom.pinch_mean3 >= 0.42 and not_at_forehead and not_sleeping:
                is_waving = (
                    (dom.horiz_path >= 0.22 and dom.horiz_path >= 1.20 * dom.vert_path)
                    or (dom.x_reversals >= 1 and dom.x_span >= 0.13)
                )
                if is_waving and abs(dom.tilt_deg) <= 105.0:
                    wave_s = float(np.clip((dom.horiz_path - 0.16) / 0.45 + 0.18 * min(dom.x_reversals, 3), 0.0, 1.0))
                    scores["HELLO"] = max(scores.get("HELLO", 0.0), float(np.clip(0.42 * dom.open_score + 0.58 * max(wave_s, 0.45), 0.0, 1.0)))
                elif abs(dom.tilt_deg) <= 46.0 and dom.d_mouth > 0.22 and scores.get("THANK_YOU", 0.0) < 0.55:
                    still_s = float(np.clip(1.0 - dom.horiz_path / 0.24, 0.0, 1.0))
                    upright_s = float(np.clip(1.0 - abs(dom.tilt_deg) / 52.0, 0.0, 1.0))
                    nz_bonus = 0.08 if abs(float(dom.palm_normal_3d[2])) >= 0.35 else 0.0
                    sc = float(np.clip(0.44 * dom.open_score + 0.34 * still_s + 0.22 * upright_s + nz_bonus, 0.0, 1.0))
                    scores["STOP"] = max(scores.get("STOP", 0.0), sc)

            if dom.is_fist and dom.d_mouth > 0.30 and (dom.x_reversals >= 1 or dom.horiz_path >= 0.22):
                shake_s = float(np.clip(dom.horiz_path / 0.42 + 0.15 * min(dom.x_reversals, 3), 0.0, 1.0))
                scores["BATHROOM"] = max(
                    scores.get("BATHROOM", 0.0),
                    float(np.clip(0.42 * dom.fist_score + 0.58 * max(shake_s, 0.45), 0.0, 1.0)),
                )

        if self._prototypes:
            emb = self.build_window_embedding()
            if emb is not None:
                for lbl, proto_list in self._prototypes.items():
                    if not proto_list:
                        continue
                    sims = [float(np.dot(emb, p)) for p in proto_list]
                    best_sim = max(sims)
                    if best_sim >= 0.84:
                        proto_score = float(np.clip((best_sim - 0.80) / 0.18, 0.0, 1.0))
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
        if "Left" in profiles and "Right" in profiles:
            hand_sep = float(np.linalg.norm(profiles["Left"].palm_xy - profiles["Right"].palm_xy)) / scale_ref

        min_chin = min(
            (min(hp.d_chin, hp.d_mouth) for hp in profiles.values()),
            default=4.0,
        )

        self._history.append(
            _MotionSample(
                ts_ms=ts_ms,
                left_palm=profiles["Left"].palm_xy if "Left" in profiles else None,
                right_palm=profiles["Right"].palm_xy if "Right" in profiles else None,
                hand_sep_norm=hand_sep,
                min_chin_dist=min_chin,
            )
        )
        while len(self._history) > 2 and (ts_ms - self._history[0].ts_ms) > self.window_ms:
            self._history.popleft()

        for hp in profiles.values():
            self._populate_stroke_metrics(hp, scale_ref)

        head_roll_signed = float(result.face.non_manual_markers[6]) if result.face is not None else 0.0
        if profiles:
            self._embed_history.append(self._frame_pose_descriptor(profiles, head_roll_signed, scale_ref))
        else:
            self._embed_history.clear()

        raw_scores = self._score_frame(result, profiles, scale_ref, ts_ms)

        # Fast-attack / responsive-decay EMA smoothing
        all_keys = set(self._ema_scores.keys()) | set(raw_scores.keys())
        for k in list(all_keys):
            raw_v = raw_scores.get(k, 0.0)
            prev_v = self._ema_scores.get(k, 0.0)
            alpha = 0.62 if raw_v >= prev_v else 0.38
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
