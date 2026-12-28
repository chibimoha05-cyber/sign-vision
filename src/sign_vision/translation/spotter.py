"""Sign boundary spotting, short dropout interpolation, resampling, and quality checks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Literal, Optional, Tuple
import numpy as np

from sign_vision.schema import (
    FACE_PRESENCE_IDX,
    LEFT_BLOCK_END,
    LEFT_BLOCK_START,
    LEFT_FACE_END,
    LEFT_FACE_START,
    NMM_END,
    NMM_START,
    RIGHT_BLOCK_END,
    RIGHT_BLOCK_START,
    RIGHT_FACE_END,
    RIGHT_FACE_START,
    TOTAL_FEATURE_DIM,
    FrameTrackingResult,
)
from sign_vision.translation.catalog import IDLE_LABEL, SignSpec

SpotterState = Literal["IDLE", "CAPTURING", "COOLDOWN"]
CaptureMode = Literal["auto", "manual"]


@dataclass(slots=True)
class ClipQualityReport:
    """Automated quality assessment of a captured temporal sign clip."""

    is_valid: bool
    score: float
    reason: str
    raw_frame_count: int
    duration_ms: float
    hand_coverage: float
    two_hand_coverage: float
    face_coverage: float
    repaired_gaps: int


@dataclass(slots=True)
class SpottedClip:
    """Completed sign segment ready for persistence or sequence classification."""

    label: str
    frames: np.ndarray
    timestamps_ms: np.ndarray
    raw_frames: np.ndarray
    raw_timestamps_ms: np.ndarray
    duration_ms: float
    peak_energy: float
    capture_mode: CaptureMode
    quality: ClipQualityReport


@dataclass(slots=True)
class SpotterEvent:
    """Per-frame telemetry and completion events emitted by `HybridSignSpotter`."""

    state: SpotterState
    capture_mode: CaptureMode
    motion_energy: float
    in_signing_zone: bool
    captured_frames: int
    completed_clip: Optional[SpottedClip] = None
    rejected_reason: Optional[str] = None
    rejected_report: Optional[ClipQualityReport] = None


def _interpolate_channel_gaps(
    arr: np.ndarray,
    presence_col: int,
    value_slices: Tuple[slice, ...],
    max_gap: int,
) -> int:
    """Linearly interpolates short absent runs (<= max_gap) bounded by valid frames."""
    n = arr.shape[0]
    if n < 3 or max_gap <= 0:
        return 0

    present = arr[:, presence_col] >= 0.5
    repaired = 0
    idx = 0

    while idx < n:
        if present[idx]:
            idx += 1
            continue

        start = idx
        while idx < n and not present[idx]:
            idx += 1
        end = idx  # first present frame after gap, or n
        gap_len = end - start

        if start > 0 and end < n and gap_len <= max_gap:
            left_i = start - 1
            right_i = end
            span = float(right_i - left_i)
            for k in range(start, end):
                alpha = float(k - left_i) / span
                for sl in value_slices:
                    arr[k, sl] = (1.0 - alpha) * arr[left_i, sl] + alpha * arr[right_i, sl]
                arr[k, presence_col] = 1.0
                repaired += 1

    return repaired


def interpolate_short_gaps(frames: np.ndarray, max_gap: int = 3) -> Tuple[np.ndarray, int]:
    """Repairs momentary 1..max_gap MediaPipe dropout frames via linear interpolation.

    Repairs Left hand, Right hand, and Face channels independently while preserving
    genuine long absences (gaps longer than `max_gap` remain zero-padded).

    Returns:
        Tuple of `(repaired_frames, total_repaired_channel_frames)`.
    """
    arr = np.asarray(frames, dtype=np.float32).copy()
    if arr.ndim != 2 or arr.shape[0] < 3:
        return arr, 0

    feat_dim = arr.shape[1]
    repaired = 0

    left_slices: Tuple[slice, ...] = (
        (slice(LEFT_BLOCK_START, LEFT_BLOCK_END), slice(LEFT_FACE_START, LEFT_FACE_END))
        if feat_dim >= TOTAL_FEATURE_DIM
        else (slice(LEFT_BLOCK_START, LEFT_BLOCK_END),)
    )
    right_slices: Tuple[slice, ...] = (
        (slice(RIGHT_BLOCK_START, RIGHT_BLOCK_END), slice(RIGHT_FACE_START, RIGHT_FACE_END))
        if feat_dim >= TOTAL_FEATURE_DIM
        else (slice(RIGHT_BLOCK_START, RIGHT_BLOCK_END),)
    )

    repaired += _interpolate_channel_gaps(arr, 0, left_slices, max_gap=max_gap)
    repaired += _interpolate_channel_gaps(arr, 1, right_slices, max_gap=max_gap)

    if feat_dim >= TOTAL_FEATURE_DIM:
        repaired += _interpolate_channel_gaps(
            arr,
            FACE_PRESENCE_IDX,
            (
                slice(NMM_START, NMM_END),
                slice(LEFT_FACE_START, LEFT_FACE_END),
                slice(RIGHT_FACE_START, RIGHT_FACE_END),
            ),
            max_gap=max_gap,
        )
        # Ensure hand-face relation blocks remain strictly zero whenever hand or face is absent
        no_left_or_face = (arr[:, 0] < 0.5) | (arr[:, FACE_PRESENCE_IDX] < 0.5)
        no_right_or_face = (arr[:, 1] < 0.5) | (arr[:, FACE_PRESENCE_IDX] < 0.5)
        arr[no_left_or_face, LEFT_FACE_START:LEFT_FACE_END] = 0.0
        arr[no_right_or_face, RIGHT_FACE_START:RIGHT_FACE_END] = 0.0

    return arr, repaired


def resample_sequence(
    frames: np.ndarray,
    target_len: int = 30,
    timestamps_ms: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly resamples a `(T_raw, F)` feature clip to fixed `(target_len, F)`.

    Uses empirical `timestamps_ms` when strictly increasing so variable camera FPS
    maps smoothly onto uniform temporal intervals; snaps binary presence flags back
    to `{0.0, 1.0}` and enforces zero-padding on absent channels.
    """
    if target_len <= 0:
        raise ValueError(f"target_len must be > 0, got {target_len}")

    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D frames array (T, F), got {arr.shape}")

    t_raw, feat_dim = arr.shape
    if timestamps_ms is not None:
        ts = np.asarray(timestamps_ms, dtype=np.float64)
        if ts.shape != (t_raw,):
            raise ValueError(f"timestamps_ms shape {ts.shape} does not match frames count {t_raw}")
    else:
        ts = np.arange(t_raw, dtype=np.float64) * (1000.0 / 30.0)

    if t_raw == 1:
        out_frames = np.repeat(arr, target_len, axis=0).astype(np.float32)
        out_ts = np.full(target_len, float(ts[0]), dtype=np.float64)
        return out_frames, out_ts

    # Use wall timestamps if monotonic with positive span; otherwise index axis
    if np.all(np.diff(ts) > 0.0) and (ts[-1] - ts[0]) > 1e-3:
        src_axis = ts
    else:
        src_axis = np.linspace(0.0, float(t_raw - 1), num=t_raw, dtype=np.float64)

    dst_axis = np.linspace(float(src_axis[0]), float(src_axis[-1]), num=target_len, dtype=np.float64)

    # Vectorized linear interpolation across all feature columns
    hi = np.searchsorted(src_axis, dst_axis, side="right")
    hi = np.clip(hi, 1, t_raw - 1)
    lo = hi - 1
    denom = np.maximum(src_axis[hi] - src_axis[lo], 1e-9)
    alpha = ((dst_axis - src_axis[lo]) / denom).astype(np.float32)[:, np.newaxis]

    out_frames = ((1.0 - alpha) * arr[lo] + alpha * arr[hi]).astype(np.float32)
    out_ts = np.interp(dst_axis, src_axis, ts).astype(np.float64)

    # Snap binary presence flags cleanly back to {0.0, 1.0}
    out_frames[:, 0] = (out_frames[:, 0] >= 0.5).astype(np.float32)
    out_frames[:, 1] = (out_frames[:, 1] >= 0.5).astype(np.float32)
    out_frames[out_frames[:, 0] < 0.5, LEFT_BLOCK_START:LEFT_BLOCK_END] = 0.0
    out_frames[out_frames[:, 1] < 0.5, RIGHT_BLOCK_START:RIGHT_BLOCK_END] = 0.0

    if feat_dim >= TOTAL_FEATURE_DIM:
        out_frames[:, FACE_PRESENCE_IDX] = (out_frames[:, FACE_PRESENCE_IDX] >= 0.5).astype(np.float32)
        no_face = out_frames[:, FACE_PRESENCE_IDX] < 0.5
        out_frames[no_face, NMM_START:NMM_END] = 0.0
        out_frames[no_face | (out_frames[:, 0] < 0.5), LEFT_FACE_START:LEFT_FACE_END] = 0.0
        out_frames[no_face | (out_frames[:, 1] < 0.5), RIGHT_FACE_START:RIGHT_FACE_END] = 0.0

    return out_frames, out_ts


def evaluate_clip_quality(
    raw_frames: np.ndarray,
    raw_timestamps_ms: np.ndarray,
    *,
    sign_spec: Optional[SignSpec] = None,
    repaired_gaps: int = 0,
    min_frames: int = 8,
    min_hand_coverage: float = 0.55,
    min_face_coverage: float = 0.40,
) -> ClipQualityReport:
    """Assesses whether a captured temporal clip meets dataset quality requirements."""
    arr = np.asarray(raw_frames, dtype=np.float32)
    ts = np.asarray(raw_timestamps_ms, dtype=np.float64)
    n = int(arr.shape[0]) if arr.ndim == 2 else 0
    duration_ms = float(max(0.0, ts[-1] - ts[0])) if n >= 2 else 0.0

    if n == 0:
        return ClipQualityReport(
            is_valid=False,
            score=0.0,
            reason="EMPTY_CLIP",
            raw_frame_count=0,
            duration_ms=0.0,
            hand_coverage=0.0,
            two_hand_coverage=0.0,
            face_coverage=0.0,
            repaired_gaps=repaired_gaps,
        )

    has_left = arr[:, 0] >= 0.5
    has_right = arr[:, 1] >= 0.5
    has_any = has_left | has_right
    has_both = has_left & has_right
    has_face = (arr[:, FACE_PRESENCE_IDX] >= 0.5) if arr.shape[1] >= TOTAL_FEATURE_DIM else np.zeros(n, dtype=bool)

    hand_cov = float(np.mean(has_any))
    two_hand_cov = float(np.mean(has_both))
    face_cov = float(np.mean(has_face))

    is_idle = sign_spec is not None and (sign_spec.kind == "idle" or sign_spec.label == IDLE_LABEL)

    if n < min_frames:
        return ClipQualityReport(
            is_valid=False,
            score=float(np.clip((n / max(1, min_frames)) * 40.0, 0.0, 40.0)),
            reason="TOO_SHORT",
            raw_frame_count=n,
            duration_ms=duration_ms,
            hand_coverage=hand_cov,
            two_hand_coverage=two_hand_cov,
            face_coverage=face_cov,
            repaired_gaps=repaired_gaps,
        )

    if is_idle:
        score = float(np.clip(85.0 + min(15.0, (n / 30.0) * 15.0), 0.0, 100.0))
        return ClipQualityReport(
            is_valid=True,
            score=score,
            reason="OK",
            raw_frame_count=n,
            duration_ms=duration_ms,
            hand_coverage=hand_cov,
            two_hand_coverage=two_hand_cov,
            face_coverage=face_cov,
            repaired_gaps=repaired_gaps,
        )

    if hand_cov <= 0.0:
        return ClipQualityReport(
            is_valid=False,
            score=0.0,
            reason="NO_HANDS",
            raw_frame_count=n,
            duration_ms=duration_ms,
            hand_coverage=hand_cov,
            two_hand_coverage=two_hand_cov,
            face_coverage=face_cov,
            repaired_gaps=repaired_gaps,
        )

    if hand_cov < min_hand_coverage:
        return ClipQualityReport(
            is_valid=False,
            score=float(hand_cov * 60.0),
            reason="LOW_HAND_COVERAGE",
            raw_frame_count=n,
            duration_ms=duration_ms,
            hand_coverage=hand_cov,
            two_hand_coverage=two_hand_cov,
            face_coverage=face_cov,
            repaired_gaps=repaired_gaps,
        )

    if sign_spec is not None and sign_spec.uses_face and face_cov < min_face_coverage:
        return ClipQualityReport(
            is_valid=False,
            score=float(min(55.0, hand_cov * 45.0 + face_cov * 25.0)),
            reason="LOW_FACE_COVERAGE",
            raw_frame_count=n,
            duration_ms=duration_ms,
            hand_coverage=hand_cov,
            two_hand_coverage=two_hand_cov,
            face_coverage=face_cov,
            repaired_gaps=repaired_gaps,
        )

    # Composite quality score in [0, 100]
    score = 50.0 * hand_cov
    if sign_spec is not None and sign_spec.min_hands >= 2:
        score += 25.0 * two_hand_cov
    else:
        score += 25.0
    if sign_spec is not None and sign_spec.uses_face:
        score += 20.0 * face_cov
    else:
        score += 20.0
    gap_penalty = min(15.0, (repaired_gaps / max(1.0, float(n))) * 30.0)
    score = float(np.clip(score + 5.0 - gap_penalty, 0.0, 100.0))

    return ClipQualityReport(
        is_valid=True,
        score=score,
        reason="OK",
        raw_frame_count=n,
        duration_ms=duration_ms,
        hand_coverage=hand_cov,
        two_hand_coverage=two_hand_cov,
        face_coverage=face_cov,
        repaired_gaps=repaired_gaps,
    )


def is_in_signing_zone(result: FrameTrackingResult, bottom_margin: float = 0.92) -> bool:
    """Returns True if at least one detected hand is raised inside the active signing zone."""
    for hand in (result.left_hand, result.right_hand):
        if hand is None:
            continue
        palm_center = (hand.raw_landmarks[0, :2] + hand.raw_landmarks[9, :2]) * 0.5
        px, py = float(palm_center[0]), float(palm_center[1])
        if 0.02 <= px <= 0.98 and 0.02 <= py <= bottom_margin:
            return True
    return False


class HybridSignSpotter:
    """Zone and motion-energy sign boundary detector with pre-roll buffering and manual mode."""

    def __init__(
        self,
        *,
        target_seq_len: int = 30,
        pre_roll_frames: int = 6,
        min_frames: int = 10,
        max_frames: int = 75,
        energy_start: float = 0.022,
        energy_stop: float = 0.010,
        static_start_frames: int = 6,
        static_hold_frames: int = 24,
        drop_end_frames: int = 6,
        settle_end_frames: int = 9,
        cooldown_frames: int = 10,
        max_gap_repair: int = 3,
        capture_mode: CaptureMode = "auto",
    ) -> None:
        self.target_seq_len = int(target_seq_len)
        self.pre_roll_frames = max(0, int(pre_roll_frames))
        self.min_frames = max(3, int(min_frames))
        self.max_frames = max(self.min_frames + 5, int(max_frames))
        self.energy_start = float(energy_start)
        self.energy_stop = float(energy_stop)
        self.static_start_frames = max(2, int(static_start_frames))
        self.static_hold_frames = max(self.min_frames, int(static_hold_frames))
        self.drop_end_frames = max(2, int(drop_end_frames))
        self.settle_end_frames = max(2, int(settle_end_frames))
        self.cooldown_frames = max(1, int(cooldown_frames))
        self.max_gap_repair = max(0, int(max_gap_repair))
        self.capture_mode: CaptureMode = capture_mode

        self._state: SpotterState = "IDLE"
        self._pre_roll: Deque[Tuple[np.ndarray, float]] = deque(maxlen=max(1, self.pre_roll_frames))
        self._active_frames: list[np.ndarray] = []
        self._active_ts: list[float] = []

        self._prev_palms: dict[str, np.ndarray] = {}
        self._prev_curls: dict[str, np.ndarray] = {}

        self._zone_hold_streak: int = 0
        self._drop_streak: int = 0
        self._settle_streak: int = 0
        self._cooldown_remaining: int = 0
        self._needs_rearm_drop: bool = False
        self._peak_energy: float = 0.0
        self._is_dynamic_capture: bool = False
        self._manual_recording: bool = False

    @property
    def state(self) -> SpotterState:
        return self._state

    def set_mode(self, mode: CaptureMode) -> None:
        """Switches between 'auto' (Hybrid Auto-Spotter) and 'manual' (Spacebar trigger)."""
        self.capture_mode = mode
        self.reset()

    def reset(self) -> None:
        """Clears internal buffers and returns spotter to IDLE."""
        self._state = "IDLE"
        self._pre_roll.clear()
        self._active_frames.clear()
        self._active_ts.clear()
        self._prev_palms.clear()
        self._prev_curls.clear()
        self._zone_hold_streak = 0
        self._drop_streak = 0
        self._settle_streak = 0
        self._cooldown_remaining = 0
        self._needs_rearm_drop = False
        self._peak_energy = 0.0
        self._is_dynamic_capture = False
        self._manual_recording = False

    def toggle_manual_capture(
        self,
        *,
        label: str,
        sign_spec: Optional[SignSpec] = None,
    ) -> Optional[SpotterEvent]:
        """Starts or stops capture manually (Spacebar override in both manual & auto modes)."""
        if self._state == "CAPTURING":
            self._manual_recording = False
            return self._finalize_capture(label=label, sign_spec=sign_spec, mode="manual", in_zone=True, energy=0.0)

        self._begin_capture(include_pre_roll=(self.capture_mode == "auto"))
        self._manual_recording = True
        return SpotterEvent(
            state="CAPTURING",
            capture_mode=self.capture_mode,
            motion_energy=0.0,
            in_signing_zone=True,
            captured_frames=len(self._active_frames),
        )

    def _compute_frame_energy(self, result: FrameTrackingResult) -> float:
        """Computes scale-aware combined global palm + finger articulation energy."""
        energies: list[float] = []
        scale = float(result.face.face_scale) if (result.face is not None and result.face.face_scale > 0.05) else 0.25

        for side, hand in (("Left", result.left_hand), ("Right", result.right_hand)):
            if hand is None:
                self._prev_palms.pop(side, None)
                self._prev_curls.pop(side, None)
                continue

            palm = ((hand.raw_landmarks[0, :2] + hand.raw_landmarks[9, :2]) * 0.5).astype(np.float32)
            curls = hand.finger_curls.astype(np.float32, copy=False) if hand.finger_curls is not None else np.zeros(5, dtype=np.float32)

            if side in self._prev_palms:
                palm_disp = float(np.linalg.norm(palm - self._prev_palms[side])) / max(scale, 0.15)
                curl_disp = float(np.mean(np.abs(curls - self._prev_curls[side])))
                # Weight global hand trajectory + local finger articulation
                energies.append(0.35 * palm_disp + 0.65 * curl_disp)

            self._prev_palms[side] = palm
            self._prev_curls[side] = curls.copy()

        return float(max(energies)) if energies else 0.0

    def _begin_capture(self, *, include_pre_roll: bool) -> None:
        self._state = "CAPTURING"
        self._active_frames.clear()
        self._active_ts.clear()
        if include_pre_roll and self.pre_roll_frames > 0:
            for vec, ts in self._pre_roll:
                self._active_frames.append(vec.copy())
                self._active_ts.append(ts)
        self._drop_streak = 0
        self._settle_streak = 0
        self._peak_energy = 0.0
        self._is_dynamic_capture = False

    def _finalize_capture(
        self,
        *,
        label: str,
        sign_spec: Optional[SignSpec],
        mode: CaptureMode,
        in_zone: bool,
        energy: float,
    ) -> SpotterEvent:
        raw_list = list(self._active_frames)
        ts_list = list(self._active_ts)

        # Trim trailing empty/drop frames accumulated while waiting for drop_end_frames
        is_idle = sign_spec is not None and (sign_spec.kind == "idle" or sign_spec.label == IDLE_LABEL)
        if mode == "auto" and not is_idle and self._drop_streak > 0 and len(raw_list) > self._drop_streak:
            trim = min(self._drop_streak, len(raw_list) - 1)
            raw_list = raw_list[:-trim]
            ts_list = ts_list[:-trim]

        peak = self._peak_energy
        self._active_frames.clear()
        self._active_ts.clear()
        self._manual_recording = False
        self._zone_hold_streak = 0
        self._drop_streak = 0
        self._settle_streak = 0
        self._state = "COOLDOWN"
        self._cooldown_remaining = self.cooldown_frames
        self._needs_rearm_drop = (mode == "auto" and in_zone and not self._is_dynamic_capture)

        if not raw_list:
            report = evaluate_clip_quality(
                np.empty((0, TOTAL_FEATURE_DIM), dtype=np.float32),
                np.empty((0,), dtype=np.float64),
                sign_spec=sign_spec,
                min_frames=self.min_frames,
            )
            return SpotterEvent(
                state=self._state,
                capture_mode=self.capture_mode,
                motion_energy=energy,
                in_signing_zone=in_zone,
                captured_frames=0,
                rejected_reason=report.reason,
                rejected_report=report,
            )

        raw_arr = np.stack(raw_list, axis=0).astype(np.float32)
        raw_ts = np.asarray(ts_list, dtype=np.float64)

        repaired_arr, repaired_gaps = interpolate_short_gaps(raw_arr, max_gap=self.max_gap_repair)
        report = evaluate_clip_quality(
            repaired_arr,
            raw_ts,
            sign_spec=sign_spec,
            repaired_gaps=repaired_gaps,
            min_frames=self.min_frames,
        )

        if not report.is_valid:
            return SpotterEvent(
                state=self._state,
                capture_mode=self.capture_mode,
                motion_energy=energy,
                in_signing_zone=in_zone,
                captured_frames=0,
                rejected_reason=report.reason,
                rejected_report=report,
            )

        resampled_frames, resampled_ts = resample_sequence(
            repaired_arr,
            target_len=self.target_seq_len,
            timestamps_ms=raw_ts,
        )
        clip = SpottedClip(
            label=label,
            frames=resampled_frames,
            timestamps_ms=resampled_ts,
            raw_frames=raw_arr,
            raw_timestamps_ms=raw_ts,
            duration_ms=report.duration_ms,
            peak_energy=float(peak),
            capture_mode=mode,
            quality=report,
        )
        return SpotterEvent(
            state=self._state,
            capture_mode=self.capture_mode,
            motion_energy=energy,
            in_signing_zone=in_zone,
            captured_frames=0,
            completed_clip=clip,
        )

    def update(
        self,
        result: FrameTrackingResult,
        *,
        label: str,
        sign_spec: Optional[SignSpec] = None,
    ) -> SpotterEvent:
        """Consumes one `FrameTrackingResult` and returns the current spotter state/event."""
        energy = self._compute_frame_energy(result)
        in_zone = is_in_signing_zone(result)
        vec = result.feature_vector
        ts = float(result.timestamp_ms)

        is_idle_target = sign_spec is not None and (sign_spec.kind == "idle" or sign_spec.label == IDLE_LABEL)
        is_static_target = sign_spec is not None and sign_spec.kind == "static"

        # Manual capture mode (or manual override active)
        if self.capture_mode == "manual" or self._manual_recording:
            if self._state == "COOLDOWN":
                self._cooldown_remaining -= 1
                if self._cooldown_remaining <= 0:
                    self._state = "IDLE"
                return SpotterEvent(
                    state=self._state,
                    capture_mode=self.capture_mode,
                    motion_energy=energy,
                    in_signing_zone=in_zone,
                    captured_frames=0,
                )

            if self._state == "CAPTURING":
                self._active_frames.append(vec.copy())
                self._active_ts.append(ts)
                self._peak_energy = max(self._peak_energy, energy)
                limit = self.target_seq_len if is_idle_target else self.max_frames
                if len(self._active_frames) >= limit:
                    return self._finalize_capture(
                        label=label,
                        sign_spec=sign_spec,
                        mode="manual",
                        in_zone=in_zone,
                        energy=energy,
                    )
                return SpotterEvent(
                    state="CAPTURING",
                    capture_mode=self.capture_mode,
                    motion_energy=energy,
                    in_signing_zone=in_zone,
                    captured_frames=len(self._active_frames),
                )

            # IDLE in manual mode: keep pre-roll warm, wait for toggle_manual_capture()
            self._pre_roll.append((vec.copy(), ts))
            return SpotterEvent(
                state="IDLE",
                capture_mode=self.capture_mode,
                motion_energy=energy,
                in_signing_zone=in_zone,
                captured_frames=0,
            )

        # AUTO MODE: Hybrid Zone + Motion Energy Gating
        if self._state == "COOLDOWN":
            self._pre_roll.append((vec.copy(), ts))
            if self._needs_rearm_drop:
                if not in_zone or energy >= self.energy_start * 1.4:
                    self._needs_rearm_drop = False
            if self._cooldown_remaining > 0:
                self._cooldown_remaining -= 1
            if self._cooldown_remaining <= 0 and not self._needs_rearm_drop:
                self._state = "IDLE"
            return SpotterEvent(
                state=self._state,
                capture_mode=self.capture_mode,
                motion_energy=energy,
                in_signing_zone=in_zone,
                captured_frames=0,
            )

        if self._state == "IDLE":
            self._pre_roll.append((vec.copy(), ts))

            # For _IDLE_ negative class in auto mode, automatically capture steady windows
            if is_idle_target:
                self._begin_capture(include_pre_roll=False)
                self._active_frames.append(vec.copy())
                self._active_ts.append(ts)
                return SpotterEvent(
                    state="CAPTURING",
                    capture_mode=self.capture_mode,
                    motion_energy=energy,
                    in_signing_zone=in_zone,
                    captured_frames=1,
                )

            if in_zone:
                self._zone_hold_streak += 1
            else:
                self._zone_hold_streak = 0

            dynamic_trigger = in_zone and (energy >= self.energy_start)
            static_trigger = in_zone and (self._zone_hold_streak >= self.static_start_frames)

            if dynamic_trigger or static_trigger:
                self._begin_capture(include_pre_roll=True)
                self._is_dynamic_capture = dynamic_trigger and not is_static_target
                self._peak_energy = energy
                return SpotterEvent(
                    state="CAPTURING",
                    capture_mode=self.capture_mode,
                    motion_energy=energy,
                    in_signing_zone=in_zone,
                    captured_frames=len(self._active_frames),
                )

            return SpotterEvent(
                state="IDLE",
                capture_mode=self.capture_mode,
                motion_energy=energy,
                in_signing_zone=in_zone,
                captured_frames=0,
            )

        # state == "CAPTURING" in AUTO mode
        self._active_frames.append(vec.copy())
        self._active_ts.append(ts)
        self._peak_energy = max(self._peak_energy, energy)
        if energy >= self.energy_start and not is_static_target:
            self._is_dynamic_capture = True

        n_captured = len(self._active_frames)

        if is_idle_target:
            if n_captured >= self.target_seq_len:
                return self._finalize_capture(
                    label=label,
                    sign_spec=sign_spec,
                    mode="auto",
                    in_zone=in_zone,
                    energy=energy,
                )
            return SpotterEvent(
                state="CAPTURING",
                capture_mode=self.capture_mode,
                motion_energy=energy,
                in_signing_zone=in_zone,
                captured_frames=n_captured,
            )

        if not in_zone:
            self._drop_streak += 1
        else:
            self._drop_streak = 0

        if energy < self.energy_stop:
            self._settle_streak += 1
        else:
            self._settle_streak = 0

        should_finish = False
        if self._drop_streak >= self.drop_end_frames:
            should_finish = True
        elif self._is_dynamic_capture and n_captured >= self.min_frames + self.pre_roll_frames and self._settle_streak >= self.settle_end_frames:
            should_finish = True
        elif not self._is_dynamic_capture and n_captured >= self.static_hold_frames:
            should_finish = True
        elif n_captured >= self.max_frames:
            should_finish = True

        if should_finish:
            return self._finalize_capture(
                label=label,
                sign_spec=sign_spec,
                mode="auto",
                in_zone=in_zone,
                energy=energy,
            )

        return SpotterEvent(
            state="CAPTURING",
            capture_mode=self.capture_mode,
            motion_energy=energy,
            in_signing_zone=in_zone,
            captured_frames=n_captured,
        )
