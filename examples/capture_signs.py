#!/usr/bin/env python3
"""Interactive dataset capture tool for Iraqi Sign Language sequence clips."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading
import time
from typing import List, Optional, Tuple

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_venv_python = (
    os.path.join(_project_root, ".venv", "Scripts", "python.exe")
    if sys.platform == "win32"
    else os.path.join(_project_root, ".venv", "bin", "python")
)
if os.path.exists(_venv_python) and os.environ.get("_SIGN_VISION_TRAMPOLINE") != "1":
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
    except ImportError:
        os.environ["_SIGN_VISION_TRAMPOLINE"] = "1"
        os.execv(_venv_python, [_venv_python] + sys.argv)

import cv2
import numpy as np

sys.path.insert(0, os.path.join(_project_root, "src"))

from sign_vision import __version__
from sign_vision.capture import ThreadedCamera
from sign_vision.engine import SignHandTracker, _fill_translucent_rect
from sign_vision.schema import SCHEMA_VERSION, TOTAL_FEATURE_DIM, FrameTrackingResult, SingleHandData
from sign_vision.translation.catalog import IDLE_LABEL, IRAQI_SIGN_CATALOG, SignSpec, get_sign_spec
from sign_vision.translation.dataset import SequenceDatasetStore
from sign_vision.translation.spotter import CaptureMode, HybridSignSpotter, SpotterEvent


def _make_synthetic_result(
    frame_idx: int,
    spec: SignSpec,
    width: int,
    height: int,
) -> FrameTrackingResult:
    """Produces deterministic synthetic tracking output that exercises auto-spotting."""
    cycle = 48
    phase = frame_idx % cycle
    active = (6 <= phase < 32) or (spec.kind == "idle")

    vec = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
    left_hand = None
    right_hand = None

    if active and spec.kind != "idle":
        # Smooth wave motion for dynamic signs; steady posture for static signs
        shift = 0.08 * np.sin((phase - 6) * 0.45) if spec.kind == "dynamic" else 0.0
        raw_r = np.zeros((21, 3), dtype=np.float32)
        raw_r[:, 0] = np.clip(0.58 + shift, 0.1, 0.9)
        raw_r[:, 1] = np.clip(0.48 - 0.04 * np.cos((phase - 6) * 0.35), 0.1, 0.85)
        px_r = np.zeros((21, 2), dtype=np.int32)
        px_r[:, 0] = (raw_r[:, 0] * width).astype(np.int32)
        px_r[:, 1] = (raw_r[:, 1] * height).astype(np.int32)
        curls = np.full(5, 0.85 if spec.kind == "static" else float(0.5 + 0.35 * np.sin(phase * 0.4)), dtype=np.float32)

        right_hand = SingleHandData(
            handedness="Right",
            confidence=0.95,
            raw_landmarks=raw_r,
            pixel_landmarks=px_r,
            normalized_landmarks=np.zeros((21, 3), dtype=np.float32),
            bounding_box=(int(width * 0.45), int(height * 0.3), int(width * 0.7), int(height * 0.65)),
            finger_curls=curls,
        )
        vec[1] = 1.0
        vec[78:141] = float(shift)
        vec[141:146] = curls
        if spec.min_hands >= 2:
            raw_l = raw_r.copy()
            raw_l[:, 0] = np.clip(0.38 - shift, 0.1, 0.9)
            px_l = px_r.copy()
            px_l[:, 0] = (raw_l[:, 0] * width).astype(np.int32)
            left_hand = SingleHandData(
                handedness="Left",
                confidence=0.93,
                raw_landmarks=raw_l,
                pixel_landmarks=px_l,
                normalized_landmarks=np.zeros((21, 3), dtype=np.float32),
                bounding_box=(int(width * 0.25), int(height * 0.3), int(width * 0.5), int(height * 0.65)),
                finger_curls=curls,
            )
            vec[0] = 1.0
            vec[2:65] = float(-shift)
            vec[65:70] = curls

    if spec.uses_face or spec.kind != "idle":
        vec[154] = 1.0

    return FrameTrackingResult(
        frame_index=frame_idx + 1,
        timestamp_ms=float((frame_idx + 1) * 33.333),
        inference_latency_ms=4.0,
        left_hand=left_hand,
        right_hand=right_hand,
        presence_mask=(1 if left_hand is not None else 0, 1 if right_hand is not None else 0),
        feature_vector=vec,
        active_backend="tasks",
        schema_version=SCHEMA_VERSION,
    )


def _draw_signing_zone_guides(frame: np.ndarray, in_zone: bool, is_capturing: bool) -> None:
    """Draws subtle corner brackets marking the active signing zone."""
    h, w = frame.shape[:2]
    x1, y1 = int(w * 0.04), int(h * 0.04)
    x2, y2 = int(w * 0.96), int(h * 0.92)
    corner = 20

    if is_capturing:
        col = (40, 80, 255)
        thick = 2
    elif in_zone:
        col = (60, 220, 130)
        thick = 2
    else:
        col = (75, 85, 98)
        thick = 1

    for cx, cy, dx, dy in (
        (x1, y1, corner, corner),
        (x2, y1, -corner, corner),
        (x1, y2, corner, -corner),
        (x2, y2, -corner, -corner),
    ):
        cv2.line(frame, (cx, cy), (cx + dx, cy), col, thick, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy), col, thick, cv2.LINE_AA)


def _render_capture_hud(
    frame: np.ndarray,
    *,
    spec: SignSpec,
    sign_idx: int,
    total_signs: int,
    saved_count: int,
    target_clips: int,
    event: SpotterEvent,
    result: FrameTrackingResult,
    fps: float,
    cam_fps: float = 0.0,
    delegate_label: str = "AUTO",
    lighting_label: str,
    energy_start: float,
    flash_msg: str,
    flash_col: Tuple[int, int, int],
    flash_active: bool,
) -> np.ndarray:
    """Render capture HUD overlays on the camera frame."""
    h, w = frame.shape[:2]
    _draw_signing_zone_guides(frame, event.in_signing_zone, event.state == "CAPTURING")

    # Top-left Target Sign Card (ROI-only translucent blend)
    card_w = min(395, max(280, w // 2 + 45))
    card_h = 98
    _fill_translucent_rect(frame, 12, 12, 12 + card_w, 12 + card_h, (14, 18, 24), 0.84)
    border_c = (45, 85, 245) if event.state == "CAPTURING" else (65, 80, 95)
    cv2.rectangle(frame, (12, 12), (12 + card_w, 12 + card_h), border_c, 1, cv2.LINE_AA)

    hands_tag = "0H" if spec.min_hands == 0 else f"{spec.min_hands}H"
    face_tag = "+FACE" if spec.uses_face else ""
    header = f"[{sign_idx + 1}/{total_signs}] {spec.label} ({spec.kind.upper()} {hands_tag}{face_tag})"
    cv2.putText(frame, header, (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 235, 255), 1, cv2.LINE_AA)

    # Progress bar
    bar_x, bar_y, bar_w, bar_h = 22, 46, card_w - 115, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (42, 48, 60), -1)
    ratio = float(np.clip(saved_count / max(1, target_clips), 0.0, 1.0))
    fill_w = int(round(bar_w * ratio))
    bar_col = (50, 235, 125) if saved_count >= target_clips else (0, 200, 255)
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_col, -1)
    cv2.putText(
        frame,
        f"{saved_count:2d}/{target_clips}",
        (bar_x + bar_w + 10, bar_y + 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (235, 240, 248),
        1,
        cv2.LINE_AA,
    )

    hint_txt = spec.hint_en[:56] + ("..." if len(spec.hint_en) > 56 else "")
    cv2.putText(frame, hint_txt, (22, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 192, 208), 1, cv2.LINE_AA)
    cam_seg = f"/{cam_fps:.0f}c" if cam_fps > 0 else ""
    cv2.putText(
        frame,
        f"{event.capture_mode.upper()} | {delegate_label} | L:{lighting_label} | {fps:4.1f}{cam_seg} FPS",
        (22, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (140, 155, 175),
        1,
        cv2.LINE_AA,
    )

    # Top-right Spotter State & Motion Energy Gauge (ROI-only blend)
    st_w, st_h = 210, 98
    sx = max(12 + card_w + 8, w - st_w - 12)
    if sx + st_w <= w - 4:
        _fill_translucent_rect(frame, sx, 12, sx + st_w, 12 + st_h, (14, 18, 24), 0.84)
        cv2.rectangle(frame, (sx, 12), (sx + st_w, 12 + st_h), border_c, 1, cv2.LINE_AA)

        if event.state == "CAPTURING":
            st_col = (50, 80, 255)
            st_txt = f"REC ({event.captured_frames:02d}f)"
            pulse = int(200 + 55 * np.sin(time.time() * 8.0))
            cv2.circle(frame, (sx + 18, 30), 6, (30, 40, pulse), -1, cv2.LINE_AA)
        elif event.state == "COOLDOWN":
            st_col = (240, 190, 60)
            st_txt = "COOLDOWN"
            cv2.circle(frame, (sx + 18, 30), 6, st_col, -1, cv2.LINE_AA)
        else:
            st_col = (70, 225, 130) if event.in_signing_zone else (140, 150, 165)
            st_txt = "READY" if event.in_signing_zone else "IDLE"
            cv2.circle(frame, (sx + 18, 30), 6, st_col, -1, cv2.LINE_AA)

        cv2.putText(frame, st_txt, (sx + 32, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.50, st_col, 1, cv2.LINE_AA)

        # Energy bar
        ex, ey, ew, eh = sx + 12, 48, st_w - 24, 10
        cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (40, 46, 56), -1)
        e_norm = float(np.clip(event.motion_energy / max(energy_start * 3.0, 1e-4), 0.0, 1.0))
        e_fill = int(round(ew * e_norm))
        e_col = (40, 120, 255) if event.motion_energy >= energy_start else (80, 200, 160)
        if e_fill > 0:
            cv2.rectangle(frame, (ex, ey), (ex + e_fill, ey + eh), e_col, -1)
        thr_x = ex + int(round(ew / 3.0))
        cv2.line(frame, (thr_x, ey - 2), (thr_x, ey + eh + 2), (240, 240, 240), 1)
        cv2.putText(
            frame,
            f"Motion E: {event.motion_energy:.3f}",
            (sx + 12, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (175, 185, 200),
            1,
            cv2.LINE_AA,
        )

        # Readiness badges: L / R / FACE
        l_col = (255, 210, 0) if result.left_hand is not None else (75, 85, 95)
        r_col = (50, 150, 255) if result.right_hand is not None else (75, 85, 95)
        f_col = (70, 235, 130) if result.face is not None else (75, 85, 95)
        cv2.putText(frame, "L", (sx + 14, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.44, l_col, 1, cv2.LINE_AA)
        cv2.putText(frame, "R", (sx + 42, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.44, r_col, 1, cv2.LINE_AA)
        cv2.putText(frame, "FACE", (sx + 74, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.40, f_col, 1, cv2.LINE_AA)

    # Save / Reject transient feedback banner (ROI-only blend)
    if flash_active and flash_msg:
        bw = min(420, w - 40)
        bx = (w - bw) // 2
        by = max(118, h - 76)
        _fill_translucent_rect(frame, bx, by, bx + bw, by + 32, (14, 18, 24), 0.88)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + 32), flash_col, 2, cv2.LINE_AA)
        cv2.putText(frame, flash_msg, (bx + 14, by + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, flash_col, 1, cv2.LINE_AA)

    # Minimal bottom hotkey bar (ROI-only blend, NO translation text)
    bar_h = 28
    _fill_translucent_rect(frame, 0, h - bar_h, w, h, (12, 15, 20), 0.85)
    keys_txt = "[N/P] Sign | [R] Ref | [M] Auto/Man | [Space] Rec | [Z] Undo | [L] Light | [F] Face | [Q] Quit"
    cv2.putText(frame, keys_txt, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (175, 188, 205), 1, cv2.LINE_AA)

    return frame


def _load_reference_cards(
    assets_dir: Path,
    specs: List[SignSpec],
    card_size: int = 288,
) -> dict[str, np.ndarray]:
    """Loads and caches sign reference images from `assets_dir/<LABEL>.(png|jpg|jpeg)`."""
    cards: dict[str, np.ndarray] = {}
    if not assets_dir.exists():
        return cards

    for spec in specs:
        found_path: Optional[Path] = None
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = assets_dir / f"{spec.label}{ext}"
            if cand.exists():
                found_path = cand
                break
        if found_path is None:
            continue
        img = cv2.imread(str(found_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        scale = min(card_size / max(1, iw), card_size / max(1, ih))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(img, (nw, nh), interpolation=interp)

        canvas = np.full((card_size, card_size, 3), (18, 22, 28), dtype=np.uint8)
        ox = (card_size - nw) // 2
        oy = (card_size - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        cards[spec.label] = canvas

    return cards


_SIDEBAR_WIDTH = 312


def _build_reference_sidebar_panel(
    height: int,
    *,
    specs: List[SignSpec],
    sign_idx: int,
    disk_counts: dict[str, int],
    target_fn,
    ref_cards: dict[str, np.ndarray],
) -> np.ndarray:
    """Renders the static reference card & catalog progress panel (cached until state changes)."""
    side_w = _SIDEBAR_WIDTH
    panel = np.full((height, side_w, 3), (16, 20, 26), dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, height), (55, 68, 84), 1)

    cur_spec = specs[sign_idx]
    cv2.putText(
        panel,
        f"REFERENCE: {cur_spec.label}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 235, 255),
        1,
        cv2.LINE_AA,
    )

    max_card_h = max(140, min(side_w - 24, height - 220))
    card_x = (side_w - max_card_h) // 2
    card_y = 34
    ref_img = ref_cards.get(cur_spec.label)
    if ref_img is not None:
        disp = cv2.resize(ref_img, (max_card_h, max_card_h), interpolation=cv2.INTER_AREA) if ref_img.shape[0] != max_card_h else ref_img
        panel[card_y : card_y + max_card_h, card_x : card_x + max_card_h] = disp
        cv2.rectangle(
            panel,
            (card_x - 1, card_y - 1),
            (card_x + max_card_h, card_y + max_card_h),
            (70, 90, 110),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.rectangle(panel, (card_x, card_y), (card_x + max_card_h, card_y + max_card_h), (26, 32, 42), -1)
        cv2.rectangle(panel, (card_x, card_y), (card_x + max_card_h, card_y + max_card_h), (65, 80, 96), 1, cv2.LINE_AA)
        msg1 = "IDLE / REST CLASS" if cur_spec.kind == "idle" else "NO REF IMAGE"
        msg2 = "Relax or move naturally" if cur_spec.kind == "idle" else f"Add assets/iraqi_signs/{cur_spec.label}.png"
        cv2.putText(panel, msg1, (card_x + 14, card_y + max_card_h // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, msg2[:30], (card_x + 12, card_y + max_card_h // 2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (160, 172, 188), 1, cv2.LINE_AA)

    list_y0 = card_y + max_card_h + 18
    cv2.line(panel, (10, list_y0 - 10), (side_w - 10, list_y0 - 10), (45, 55, 68), 1)
    avail_h = max(0, height - list_y0 - 8)
    row_h = max(13, min(18, avail_h // max(1, len(specs))))

    for i, sp in enumerate(specs):
        ry = list_y0 + i * row_h
        if ry + 10 > height:
            break
        cnt = disk_counts.get(sp.label, 0)
        tgt = target_fn(sp)
        is_cur = i == sign_idx
        is_done = cnt >= tgt

        if is_cur:
            cv2.rectangle(panel, (8, ry - 10), (side_w - 8, ry + 4), (32, 48, 66), -1)
        marker = ">" if is_cur else ("+" if is_done else " ")
        txt_col = (0, 240, 255) if is_cur else ((70, 230, 130) if is_done else (175, 186, 200))
        left_txt = f"{marker} {i + 1:2d}. {sp.label}"
        cnt_txt = f"{cnt:2d}/{tgt}"
        cv2.putText(panel, left_txt, (14, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.36, txt_col, 1, cv2.LINE_AA)
        cv2.putText(panel, cnt_txt, (side_w - 56, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.36, txt_col, 1, cv2.LINE_AA)

    return panel


def _attach_reference_sidebar(
    cam_canvas: np.ndarray,
    *,
    specs: List[SignSpec],
    sign_idx: int,
    disk_counts: dict[str, int],
    target_fn,
    ref_cards: dict[str, np.ndarray],
) -> np.ndarray:
    """One-shot convenience wrapper that builds and attaches the reference sidebar."""
    panel = _build_reference_sidebar_panel(
        cam_canvas.shape[0],
        specs=specs,
        sign_idx=sign_idx,
        disk_counts=disk_counts,
        target_fn=target_fn,
        ref_cards=ref_cards,
    )
    return np.hstack([cam_canvas, panel])


class _AsyncTrackerWorker:
    """Decouples background MediaPipe inference from the 60 FPS display loop.

    Uses a 1-slot latest-frame mailbox so intermediate frames are dropped cleanly
    without queueing lag, and emits a monotonically increasing `result_seq` so
    `HybridSignSpotter` consumes every unique tracked result exactly once.
    """

    def __init__(self, tracker: SignHandTracker) -> None:
        self._tracker = tracker
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._pending_frame: Optional[np.ndarray] = None
        self._pending_ts_ms: float = 0.0
        self._pending_seq: int = 0

        self._latest_result: Optional[FrameTrackingResult] = None
        self._latest_result_seq: int = 0
        self._infer_fps: float = 0.0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="SignVisionAsyncTracker", daemon=True)
        self._thread.start()

    def submit(self, frame_bgr: np.ndarray, timestamp_ms: float) -> None:
        with self._cond:
            self._pending_frame = frame_bgr.copy()
            self._pending_ts_ms = float(timestamp_ms)
            self._pending_seq += 1
            self._cond.notify()

    def get_latest(self) -> Tuple[Optional[FrameTrackingResult], int, float]:
        with self._lock:
            return self._latest_result, self._latest_result_seq, self._infer_fps

    def _loop(self) -> None:
        last_processed_seq = 0
        last_t = time.perf_counter()
        fps_ema = 0.0
        while self._running:
            with self._cond:
                while self._running and self._pending_seq == last_processed_seq:
                    self._cond.wait(timeout=0.05)
                if not self._running:
                    break
                frame = self._pending_frame
                ts_ms = self._pending_ts_ms
                seq = self._pending_seq

            if frame is None:
                continue

            res = self._tracker.process_frame(frame, timestamp_ms=ts_ms)
            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            with self._lock:
                self._latest_result = res
                self._latest_result_seq = seq
                self._infer_fps = fps_ema
            last_processed_seq = seq

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None


def run_capture_studio(
    *,
    output_dir: str = "data/iraqi_signs",
    assets_dir: Optional[str] = None,
    labels: Optional[List[str]] = None,
    target_clips: Optional[int] = None,
    seq_len: int = 30,
    signer_id: str = "signer_01",
    initial_mode: CaptureMode = "auto",
    camera_id: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: int = 60,
    inference_width: int = 480,
    face_cadence: int = 3,
    delegate: str = "auto",
    async_tracker: bool = True,
    preferred_backend: str = "auto",
    anti_blur_mode: bool = False,
    enhance_lighting: bool = False,
    enable_face_tracking: bool = True,
    beep: bool = True,
    synthetic: bool = False,
    headless: bool = False,
    max_frames: Optional[int] = None,
) -> dict[str, int]:
    """Runs the interactive Iraqi Sign Language Smart Capture Studio (optimized for 60 FPS)."""
    if labels:
        selected_specs: List[SignSpec] = []
        for raw_lbl in labels:
            spec = get_sign_spec(raw_lbl)
            if spec is None:
                spec = SignSpec(
                    label=raw_lbl.strip().upper(),
                    name_ar=raw_lbl.strip(),
                    name_en=raw_lbl.strip(),
                    kind="idle" if raw_lbl.strip().upper() == IDLE_LABEL else "dynamic",
                    min_hands=0 if raw_lbl.strip().upper() == IDLE_LABEL else 1,
                    uses_face=False,
                    recommended_clips=target_clips or 25,
                    hint_en=f"Custom sign '{raw_lbl.strip()}'",
                )
            selected_specs.append(spec)
    else:
        selected_specs = list(IRAQI_SIGN_CATALOG)

    store = SequenceDatasetStore(output_dir)
    resolved_assets = Path(assets_dir) if assets_dir is not None else (Path(_project_root) / "assets" / "iraqi_signs")
    ref_cards = _load_reference_cards(resolved_assets, selected_specs, card_size=288)

    tracker = SignHandTracker(
        max_num_hands=2,
        enable_smoothing=True,
        inference_width=inference_width,
        enhance_lighting=enhance_lighting,
        preferred_backend=preferred_backend,
        delegate=delegate,  # type: ignore[arg-type]
        enable_face_tracking=enable_face_tracking,
        face_inference_width=256,
        face_cadence=max(1, int(face_cadence)),
        parallel_face_inference=True,
        non_blocking_face=True,
    )

    cam: Optional[ThreadedCamera] = None
    if not synthetic:
        try:
            cam = ThreadedCamera(
                device_index=camera_id,
                width=width,
                height=height,
                target_fps=target_fps,
                mirror=True,
                anti_blur_mode=anti_blur_mode,
            )
            cam.start()
        except Exception as exc:
            print(f"Warning: Could not open camera {camera_id} ({exc}). Switching to synthetic mode.")
            synthetic = True

    # Scale spotter frame budgets cleanly to effective tracking cadence
    use_async = bool(async_tracker and not synthetic)
    eff_fps = cam.actual_fps if (cam is not None and cam.actual_fps >= 15.0) else (30.0 if synthetic else float(target_fps))
    spotter_fps = min(eff_fps, 40.0) if use_async else eff_fps
    fps_mult = max(1.0, min(2.0, spotter_fps / 30.0))
    spotter = HybridSignSpotter(
        target_seq_len=seq_len,
        pre_roll_frames=int(round(6 * fps_mult)),
        min_frames=int(round(10 * fps_mult)),
        max_frames=int(round(75 * fps_mult)),
        static_start_frames=int(round(6 * fps_mult)),
        static_hold_frames=int(round(24 * fps_mult)),
        drop_end_frames=int(round(6 * fps_mult)),
        settle_end_frames=int(round(9 * fps_mult)),
        cooldown_frames=int(round(10 * fps_mult)),
        capture_mode=initial_mode,
    )

    print(f"SignVision {__version__} - Iraqi Sign Capture ({SCHEMA_VERSION})")
    print(f"Output:  {store.root_dir.resolve()} | signer={signer_id} | seq_len={seq_len}")
    print(f"Backend: {tracker.active_backend_name}/{tracker.active_delegate} | width={inference_width}px | face_cadence=1/{face_cadence}")
    print(f"Classes: {len(selected_specs)} -> {[s.label for s in selected_specs]}")

    can_display = not headless and (os.environ.get("DISPLAY") is not None or sys.platform == "win32")
    window_name = f"SignVision v{__version__} - Iraqi Sign Capture Studio"
    if can_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, min(1360, max(960, width + 312)), min(760, max(540, height)))

    sign_idx = 0
    saved_history: List[Tuple[str, Path]] = []
    session_saved: dict[str, int] = {spec.label: 0 for spec in selected_specs}
    disk_counts: dict[str, int] = {spec.label: store.count_clips(spec.label) for spec in selected_specs}

    show_face = enable_face_tracking
    show_reference = True
    lighting_label = "AUTO_GAMMA" if enhance_lighting else "OFF"
    delegate_label = tracker.active_delegate.upper()
    flash_msg = ""
    flash_col: Tuple[int, int, int] = (50, 235, 130)
    flash_until = 0.0

    # Pre-allocated composite buffer & cached sidebar panel (zero per-frame hstack)
    composite_buf: Optional[np.ndarray] = None
    cached_sidebar_key: Optional[Tuple[int, int, int]] = None
    sidebar_version: int = 0

    last_consumed_idx = -1
    frame_idx = 0
    fps_hist: List[float] = []
    last_t = time.perf_counter()

    async_worker: Optional[_AsyncTrackerWorker] = None
    last_spotted_seq = 0
    last_event = SpotterEvent(
        state="IDLE",
        capture_mode=spotter.capture_mode,
        motion_energy=0.0,
        in_signing_zone=False,
        captured_frames=0,
    )
    if use_async:
        async_worker = _AsyncTrackerWorker(tracker)
        async_worker.start()

    def _current_target(spec: SignSpec) -> int:
        return int(target_clips) if target_clips is not None else spec.recommended_clips

    try:
        while True:
            cur_spec = selected_specs[sign_idx]
            frame_ts_ms: Optional[float] = None
            result: Optional[FrameTrackingResult] = None
            is_fresh_result = False

            if synthetic:
                frame_bgr = np.full((height, width, 3), (22, 26, 34), dtype=np.uint8)
                result = _make_synthetic_result(frame_idx, cur_spec, width, height)
                is_fresh_result = True
            else:
                assert cam is not None
                ok, frame_bgr, new_idx, frame_ts = cam.read_new_frame(
                    last_consumed_index=last_consumed_idx, timeout=0.05
                )
                if not ok or frame_bgr is None:
                    continue
                last_consumed_idx = new_idx
                frame_ts_ms = frame_ts * 1000.0
                if async_worker is not None:
                    async_worker.submit(frame_bgr, frame_ts_ms)
                    latest_res, latest_seq, _ = async_worker.get_latest()
                    result = latest_res
                    if result is not None and latest_seq > last_spotted_seq:
                        last_spotted_seq = latest_seq
                        is_fresh_result = True
                else:
                    result = tracker.process_frame(frame_bgr, timestamp_ms=frame_ts_ms)
                    is_fresh_result = True

            if result is not None and is_fresh_result:
                event = spotter.update(result, label=cur_spec.label, sign_spec=cur_spec)
                last_event = event
            else:
                event = SpotterEvent(
                    state=last_event.state,
                    capture_mode=spotter.capture_mode,
                    motion_energy=last_event.motion_energy,
                    in_signing_zone=last_event.in_signing_zone,
                    captured_frames=last_event.captured_frames,
                )

            now_wall = time.perf_counter()
            dt = now_wall - last_t
            last_t = now_wall
            fps_hist.append(1.0 / dt if dt > 0 else 0.0)
            if len(fps_hist) > 45:
                fps_hist.pop(0)
            avg_fps = sum(fps_hist) / len(fps_hist)

            if event.completed_clip is not None and result is not None:
                clip = event.completed_clip
                saved_path = store.save_clip(
                    label=clip.label,
                    frames=clip.frames,
                    timestamps_ms=clip.timestamps_ms,
                    backend=result.active_backend,
                    recorded_fps=avg_fps if not synthetic else float(target_fps),
                    raw_frames=clip.raw_frames,
                    raw_timestamps_ms=clip.raw_timestamps_ms,
                    extra_metadata={
                        "name_ar": cur_spec.name_ar,
                        "name_en": cur_spec.name_en,
                        "sign_kind": cur_spec.kind,
                        "capture_mode": clip.capture_mode,
                        "quality_score": round(clip.quality.score, 2),
                        "hand_coverage": round(clip.quality.hand_coverage, 3),
                        "two_hand_coverage": round(clip.quality.two_hand_coverage, 3),
                        "face_coverage": round(clip.quality.face_coverage, 3),
                        "repaired_gaps": clip.quality.repaired_gaps,
                        "peak_energy": round(clip.peak_energy, 4),
                        "signer_id": signer_id,
                    },
                )
                saved_history.append((clip.label, saved_path))
                session_saved[clip.label] = session_saved.get(clip.label, 0) + 1
                disk_counts[clip.label] = disk_counts.get(clip.label, 0) + 1
                sidebar_version += 1

                flash_msg = (
                    f"SAVED {clip.label} (#{disk_counts[clip.label]}) | "
                    f"{clip.quality.raw_frame_count}f -> {seq_len}f | Q:{clip.quality.score:.0f}%"
                )
                flash_col = (55, 240, 130)
                flash_until = now_wall + 1.4
                print(
                    f"  [SAVED] {clip.label:10s} -> {saved_path.name} "
                    f"(raw={clip.quality.raw_frame_count}f, dur={clip.duration_ms:.0f}ms, "
                    f"Q={clip.quality.score:.0f}%, gaps={clip.quality.repaired_gaps})"
                )
                if beep and not headless:
                    sys.stdout.write("\a")
                    sys.stdout.flush()

            elif event.rejected_reason is not None:
                flash_msg = f"REJECTED ({event.rejected_reason}) - try again"
                flash_col = (60, 85, 255)
                flash_until = now_wall + 1.3
                print(f"  [REJECTED] {cur_spec.label}: {event.rejected_reason}")

            if can_display:
                if result is not None:
                    canvas = tracker.draw_overlays(
                        frame_bgr,
                        result,
                        draw_hud=False,
                        draw_kinematics=False,
                        show_face=show_face,
                        show_hands=True,
                        in_place=True,
                    )
                else:
                    canvas = frame_bgr
                dummy_res = result or FrameTrackingResult(
                    frame_index=0,
                    timestamp_ms=0.0,
                    inference_latency_ms=0.0,
                    left_hand=None,
                    right_hand=None,
                    presence_mask=(0, 0),
                    feature_vector=np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32),
                )
                canvas = _render_capture_hud(
                    canvas,
                    spec=cur_spec,
                    sign_idx=sign_idx,
                    total_signs=len(selected_specs),
                    saved_count=disk_counts[cur_spec.label],
                    target_clips=_current_target(cur_spec),
                    event=event,
                    result=dummy_res,
                    fps=avg_fps,
                    cam_fps=cam.hardware_fps if cam is not None else 0.0,
                    delegate_label=delegate_label,
                    lighting_label=lighting_label,
                    energy_start=spotter.energy_start,
                    flash_msg=flash_msg,
                    flash_col=flash_col,
                    flash_active=(now_wall < flash_until),
                )
                if show_reference:
                    ch, cw = canvas.shape[:2]
                    if composite_buf is None or composite_buf.shape[0] != ch or composite_buf.shape[1] != cw + _SIDEBAR_WIDTH:
                        composite_buf = np.empty((ch, cw + _SIDEBAR_WIDTH, 3), dtype=np.uint8)
                        cached_sidebar_key = None
                    np.copyto(composite_buf[:, :cw], canvas)
                    s_key = (ch, sign_idx, sidebar_version)
                    if cached_sidebar_key != s_key:
                        composite_buf[:, cw:] = _build_reference_sidebar_panel(
                            ch,
                            specs=selected_specs,
                            sign_idx=sign_idx,
                            disk_counts=disk_counts,
                            target_fn=_current_target,
                            ref_cards=ref_cards,
                        )
                        cached_sidebar_key = s_key
                    display_out = composite_buf
                else:
                    display_out = canvas
                cv2.imshow(window_name, display_out)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord("r"), ord("R")):
                    show_reference = not show_reference
                    print(f"-> Reference panel: {'ON' if show_reference else 'OFF'}")
                elif key in (ord("n"), ord("N")):
                    sign_idx = (sign_idx + 1) % len(selected_specs)
                    spotter.reset()
                    nxt = selected_specs[sign_idx]
                    print(f"-> Switched sign to [{sign_idx + 1}/{len(selected_specs)}] {nxt.label} ({nxt.name_ar})")
                elif key in (ord("p"), ord("P")):
                    sign_idx = (sign_idx - 1) % len(selected_specs)
                    spotter.reset()
                    prv = selected_specs[sign_idx]
                    print(f"-> Switched sign to [{sign_idx + 1}/{len(selected_specs)}] {prv.label} ({prv.name_ar})")
                elif key in (ord("m"), ord("M")):
                    new_mode: CaptureMode = "manual" if spotter.capture_mode == "auto" else "auto"
                    spotter.set_mode(new_mode)
                    flash_msg = f"CAPTURE MODE: {new_mode.upper()}"
                    flash_col = (0, 220, 255)
                    flash_until = now_wall + 1.1
                    print(f"-> Capture mode: {new_mode.upper()}")
                elif key == 32:  # Space
                    manual_ev = spotter.toggle_manual_capture(label=cur_spec.label, sign_spec=cur_spec)
                    if manual_ev is not None and manual_ev.completed_clip is not None:
                        clip = manual_ev.completed_clip
                        saved_path = store.save_clip(
                            label=clip.label,
                            frames=clip.frames,
                            timestamps_ms=clip.timestamps_ms,
                            backend=result.active_backend if result is not None else tracker.active_backend_name,
                            recorded_fps=avg_fps if not synthetic else float(target_fps),
                            raw_frames=clip.raw_frames,
                            raw_timestamps_ms=clip.raw_timestamps_ms,
                            extra_metadata={
                                "name_ar": cur_spec.name_ar,
                                "name_en": cur_spec.name_en,
                                "sign_kind": cur_spec.kind,
                                "capture_mode": "manual",
                                "quality_score": round(clip.quality.score, 2),
                                "hand_coverage": round(clip.quality.hand_coverage, 3),
                                "two_hand_coverage": round(clip.quality.two_hand_coverage, 3),
                                "face_coverage": round(clip.quality.face_coverage, 3),
                                "repaired_gaps": clip.quality.repaired_gaps,
                                "peak_energy": round(clip.peak_energy, 4),
                                "signer_id": signer_id,
                            },
                        )
                        saved_history.append((clip.label, saved_path))
                        session_saved[clip.label] = session_saved.get(clip.label, 0) + 1
                        disk_counts[clip.label] = disk_counts.get(clip.label, 0) + 1
                        sidebar_version += 1
                        flash_msg = f"SAVED (MANUAL) {clip.label} (#{disk_counts[clip.label]}) Q:{clip.quality.score:.0f}%"
                        flash_col = (55, 240, 130)
                        flash_until = now_wall + 1.4
                        print(f"  [SAVED-MANUAL] {clip.label} -> {saved_path.name} (Q={clip.quality.score:.0f}%)")
                    elif manual_ev is not None and manual_ev.rejected_reason is not None:
                        flash_msg = f"REJECTED ({manual_ev.rejected_reason})"
                        flash_col = (60, 85, 255)
                        flash_until = now_wall + 1.2
                elif key in (8, 127, ord("z"), ord("Z")):
                    if saved_history:
                        last_lbl, last_path = saved_history.pop()
                        if last_path.exists():
                            last_path.unlink()
                        disk_counts[last_lbl] = max(0, disk_counts.get(last_lbl, 1) - 1)
                        session_saved[last_lbl] = max(0, session_saved.get(last_lbl, 1) - 1)
                        sidebar_version += 1
                        flash_msg = f"UNDONE: Deleted {last_lbl} ({last_path.name})"
                        flash_col = (0, 200, 255)
                        flash_until = now_wall + 1.4
                        print(f"  [UNDO] Deleted {last_path}")
                    else:
                        flash_msg = "Nothing to undo in this session"
                        flash_col = (160, 170, 185)
                        flash_until = now_wall + 1.0
                elif key in (ord("l"), ord("L")):
                    lighting_label = tracker.cycle_lighting_mode()
                    flash_msg = f"LIGHTING: {lighting_label}"
                    flash_col = (0, 225, 255)
                    flash_until = now_wall + 1.0
                    print(f"-> Lighting mode: {lighting_label}")
                elif key in (ord("f"), ord("F")):
                    show_face = not show_face
                elif key in (ord("e"), ord("E")) and cam is not None:
                    st = cam.set_anti_blur(not cam.anti_blur_mode)
                    print(f"-> Anti-Blur: {'ON' if st else 'OFF'}")
                elif key == ord("[") and cam is not None:
                    print(f"-> Exposure: {cam.adjust_exposure(-20)}")
                elif key == ord("]") and cam is not None:
                    print(f"-> Exposure: {cam.adjust_exposure(+20)}")

            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break
    finally:
        if async_worker is not None:
            async_worker.stop()
        if cam is not None:
            cam.stop()
        tracker.close()
        if can_display:
            cv2.destroyAllWindows()

    print(f"\nCapture session summary ({frame_idx} frames):")
    for spec in selected_specs:
        tgt = _current_target(spec)
        total_now = disk_counts[spec.label]
        added = session_saved[spec.label]
        status = "DONE" if total_now >= tgt else "TODO"
        print(f"  [{status}] {spec.label:12s} ({spec.name_en:14s}) : {total_now:3d}/{tgt:<3d} (+{added})")
    return disk_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="SignVision Iraqi Sign Language Smart Capture Studio")
    parser.add_argument("--output-dir", type=str, default="data/iraqi_signs", help="Root folder for saved .npz clips")
    parser.add_argument("--assets-dir", type=str, default=None, help="Folder containing <LABEL>.png reference cards")
    parser.add_argument("--labels", type=str, nargs="*", default=None, help="Optional subset of sign labels to capture")
    parser.add_argument("--clips", type=int, default=None, help="Target clips per sign (default: catalog recommendation)")
    parser.add_argument("--seq-len", type=int, default=30, help="Resampled frames per clip (default: 30)")
    parser.add_argument("--signer", type=str, default="signer_01", help="Signer identifier stored in clip metadata")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "manual"], help="Initial capture trigger mode")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Camera frame width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Camera frame height (default: 480)")
    parser.add_argument("--fps", type=int, default=60, help="Target camera FPS (default: 60)")
    parser.add_argument("--inference-width", type=int, default=480, help="Downscaled inference width px (default: 480)")
    parser.add_argument("--face-cadence", type=int, default=3, help="Run FaceLandmarker every N frames (default: 3)")
    parser.add_argument("--delegate", type=str, default="auto", choices=["auto", "gpu", "cpu"], help="MediaPipe delegate (default: auto)")
    parser.add_argument("--sync-tracker", action="store_true", help="Disable async decoupled tracker thread (run inline)")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "tasks", "solutions", "mediapipe", "rtmpose"])
    parser.add_argument("--anti-blur", action="store_true", help="Enable fast-shutter exposure mode")
    parser.add_argument("--enhance-lighting", action="store_true", help="Start with Auto-Gamma lighting enhancement enabled")
    parser.add_argument("--no-face", action="store_true", help="Disable face landmark tracking")
    parser.add_argument("--no-beep", action="store_true", help="Disable terminal beep on clip save")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic capture self-test without webcam")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI window")
    parser.add_argument("--frames", type=int, default=None, help="Stop after N frames")

    args = parser.parse_args()
    frames = args.frames if args.frames is not None else (120 if args.synthetic else None)

    run_capture_studio(
        output_dir=args.output_dir,
        assets_dir=args.assets_dir,
        labels=args.labels,
        target_clips=args.clips,
        seq_len=args.seq_len,
        signer_id=args.signer,
        initial_mode=args.mode,
        camera_id=args.camera,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        inference_width=args.inference_width,
        face_cadence=args.face_cadence,
        delegate=args.delegate,
        async_tracker=not args.sync_tracker,
        preferred_backend=args.backend,
        anti_blur_mode=args.anti_blur,
        enhance_lighting=args.enhance_lighting,
        enable_face_tracking=not args.no_face,
        beep=not args.no_beep,
        synthetic=args.synthetic,
        headless=args.headless,
        max_frames=frames,
    )


if __name__ == "__main__":
    main()
