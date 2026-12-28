#!/usr/bin/env python3
"""Live Iraqi Sign Language viewer with automatic side-panel sign card display."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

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
from sign_vision.schema import SCHEMA_VERSION, FrameTrackingResult
from sign_vision.translation.catalog import IRAQI_SIGN_CATALOG, SignSpec
from sign_vision.translation.iraqi_live import IraqiSignRecognizer, LiveSignState

_SIDEBAR_WIDTH = 344
_LIVE_SPECS: List[SignSpec] = [s for s in IRAQI_SIGN_CATALOG if s.kind != "idle"]


def _load_card_assets(
    assets_dir: Path,
    specs: List[SignSpec],
    large_size: int = 276,
    thumb_size: int = 72,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Loads & pre-scales large cards and compact grid thumbnails once at startup."""
    large_cards: Dict[str, np.ndarray] = {}
    thumb_cards: Dict[str, np.ndarray] = {}
    if not assets_dir.exists():
        return large_cards, thumb_cards

    for spec in specs:
        found: Optional[Path] = None
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = assets_dir / f"{spec.label}{ext}"
            if cand.exists():
                found = cand
                break
        if found is None:
            continue
        img = cv2.imread(str(found), cv2.IMREAD_COLOR)
        if img is None:
            continue

        ih, iw = img.shape[:2]
        for target_dict, sz in ((large_cards, large_size), (thumb_cards, thumb_size)):
            scale = min(sz / max(1, iw), sz / max(1, ih))
            nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
            interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            resized = cv2.resize(img, (nw, nh), interpolation=interp)
            box = np.full((sz, sz, 3), (18, 22, 28), dtype=np.uint8)
            ox = (sz - nw) // 2
            oy = (sz - nh) // 2
            box[oy : oy + nh, ox : ox + nw] = resized
            target_dict[spec.label] = box

    return large_cards, thumb_cards


class _AsyncLiveTracker:
    """Decoupled background tracker worker keeping UI/camera locked at full speed."""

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
        self._latest_seq: int = 0
        self._infer_fps: float = 0.0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="SignVisionLiveTracker", daemon=True)
        self._thread.start()

    def submit(self, frame_bgr: np.ndarray, timestamp_ms: float) -> None:
        with self._cond:
            self._pending_frame = frame_bgr.copy()
            self._pending_ts_ms = float(timestamp_ms)
            self._pending_seq += 1
            self._cond.notify()

    def get_latest(self) -> Tuple[Optional[FrameTrackingResult], int, float]:
        with self._lock:
            return self._latest_result, self._latest_seq, self._infer_fps

    def _loop(self) -> None:
        last_seq = 0
        last_t = time.perf_counter()
        fps_ema = 0.0
        while self._running:
            with self._cond:
                while self._running and self._pending_seq == last_seq:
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
            inst = 1.0 / dt if dt > 0 else 0.0
            fps_ema = inst if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst)

            with self._lock:
                self._latest_result = res
                self._latest_seq = seq
                self._infer_fps = fps_ema
            last_seq = seq

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None


def _compute_sidebar_grid_boxes(
    height: int,
    sidebar_x0: int,
) -> Tuple[int, int, int, List[Tuple[int, int, int, int, str]]]:
    """Computes deterministic card size and 12 thumbnail hit-boxes `(x1, y1, x2, y2, label)`."""
    w = _SIDEBAR_WIDTH
    grid_rows, grid_cols, thumb_gap, grid_pad_x = 3, 4, 6, 12
    avail_for_card = max(145, height - 228)
    card_sz = min(236, w - 32, avail_for_card)
    card_x = (w - card_sz) // 2
    card_y = 36

    grid_top = card_y + card_sz + 38
    avail_h = max(60, height - grid_top - 8)
    avail_w = w - 2 * grid_pad_x
    cell_w = (avail_w - (grid_cols - 1) * thumb_gap) // grid_cols
    cell_h = (avail_h - (grid_rows - 1) * thumb_gap) // grid_rows
    thumb_sz = max(28, min(cell_w, cell_h))
    row_total_w = grid_cols * thumb_sz + (grid_cols - 1) * thumb_gap
    grid_x0 = (w - row_total_w) // 2

    boxes: List[Tuple[int, int, int, int, str]] = []
    for idx, spec in enumerate(_LIVE_SPECS[:12]):
        r = idx // grid_cols
        c = idx % grid_cols
        tx = grid_x0 + c * (thumb_sz + thumb_gap)
        ty = grid_top + r * (thumb_sz + thumb_gap)
        if ty + thumb_sz <= height - 2:
            boxes.append((sidebar_x0 + tx, ty, sidebar_x0 + tx + thumb_sz, ty + thumb_sz, spec.label))
    return card_x, card_y, card_sz, boxes


def _build_live_sidebar(
    height: int,
    *,
    specs: List[SignSpec],
    state: LiveSignState,
    large_cards: Dict[str, np.ndarray],
    thumb_cards: Dict[str, np.ndarray],
    preview_label: Optional[str] = None,
    proto_counts: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """Builds the auto-switching sign card panel + live Top-2 meter + 4x3 clickable grid."""
    w = _SIDEBAR_WIDTH
    panel = np.full((height, w, 3), (15, 19, 25), dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, height), (55, 68, 84), 1)

    active = state.active_sign
    cand = state.candidate_sign
    card_x, card_y, card_sz, boxes = _compute_sidebar_grid_boxes(height, sidebar_x0=0)

    # Active live detection overrides manual thumbnail preview
    shown_label = active if active is not None else preview_label
    if active is not None:
        hdr_col = (0, 215, 255) if state.is_holding_last else (55, 245, 140)
        tag = "HOLD" if state.is_holding_last else f"{int(round(state.confidence * 100))}%"
        hdr_txt = f"DETECTED: {active} ({tag})"
    elif preview_label is not None:
        hdr_col = (255, 205, 70)
        hdr_txt = f"PREVIEW: {preview_label} ([T] Teach)"
    elif cand is not None:
        hdr_col = (0, 200, 255)
        hdr_txt = f"SENSING: {cand} ({int(round(state.candidate_confidence * 100))}%)"
    else:
        hdr_col = (145, 160, 178)
        hdr_txt = "PERFORM ANY SIGN"

    cv2.putText(panel, hdr_txt, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.47, hdr_col, 1, cv2.LINE_AA)

    # Main Auto-Switching Sign Card
    card_img = large_cards.get(shown_label) if shown_label is not None else None
    if card_img is not None:
        disp = cv2.resize(card_img, (card_sz, card_sz), interpolation=cv2.INTER_AREA) if card_img.shape[0] != card_sz else card_img
        panel[card_y : card_y + card_sz, card_x : card_x + card_sz] = disp
        if active is not None:
            border_col = (0, 210, 255) if state.is_holding_last else (55, 245, 140)
        else:
            border_col = (255, 205, 70)
        cv2.rectangle(panel, (card_x - 2, card_y - 2), (card_x + card_sz + 1, card_y + card_sz + 1), border_col, 2, cv2.LINE_AA)
    else:
        cv2.rectangle(panel, (card_x, card_y), (card_x + card_sz, card_y + card_sz), (22, 27, 36), -1)
        cv2.rectangle(panel, (card_x, card_y), (card_x + card_sz, card_y + card_sz), (55, 68, 84), 1, cv2.LINE_AA)
        cv2.putText(
            panel,
            "WAITING FOR SIGN",
            (card_x + max(10, (card_sz - 150) // 2), card_y + card_sz // 2 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (130, 145, 165),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            "Click any card below to inspect",
            (card_x + max(8, (card_sz - 190) // 2), card_y + card_sz // 2 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (95, 110, 128),
            1,
            cv2.LINE_AA,
        )

    # Confidence bar + Live Top-2 sensing readout right beneath the main card
    bar_y = card_y + card_sz + 8
    bar_w = card_sz
    cv2.rectangle(panel, (card_x, bar_y), (card_x + bar_w, bar_y + 6), (36, 42, 54), -1)
    if active is not None and not state.is_holding_last:
        fill = int(round(bar_w * np.clip(state.confidence, 0.0, 1.0)))
        cv2.rectangle(panel, (card_x, bar_y), (card_x + fill, bar_y + 6), (55, 245, 140), -1)
    elif cand is not None:
        fill = int(round(bar_w * np.clip(state.candidate_progress, 0.0, 1.0)))
        cv2.rectangle(panel, (card_x, bar_y), (card_x + fill, bar_y + 6), (0, 210, 255), -1)

    if state.top_candidates:
        top_txt = " | ".join(f"{lbl}:{int(round(sc * 100))}%" for lbl, sc in state.top_candidates[:2])
    else:
        top_txt = "Click card: preview | [T]: teach your style"
    cv2.putText(panel, top_txt[:42], (14, bar_y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (150, 168, 190), 1, cv2.LINE_AA)

    # Compact 4x3 clickable visual reference grid of all 12 signs
    if boxes:
        grid_top = boxes[0][1]
        cv2.line(panel, (12, grid_top - 6), (w - 12, grid_top - 6), (42, 52, 66), 1)

    p_counts = proto_counts or {}
    for tx, ty, tx2, ty2, lbl in boxes:
        thumb_sz = tx2 - tx
        t_img = thumb_cards.get(lbl)
        if t_img is not None:
            t_disp = cv2.resize(t_img, (thumb_sz, thumb_sz), interpolation=cv2.INTER_AREA) if t_img.shape[0] != thumb_sz else t_img
            panel[ty : ty + thumb_sz, tx : tx + thumb_sz] = t_disp
        else:
            cv2.rectangle(panel, (tx, ty), (tx2, ty2), (28, 34, 44), -1)

        is_active = lbl == active
        is_prev = (not is_active) and (lbl == preview_label)
        is_cand = (not is_active) and (not is_prev) and (lbl == cand)

        if is_active:
            cv2.rectangle(panel, (tx - 1, ty - 1), (tx2, ty2), (55, 245, 140), 2, cv2.LINE_AA)
        elif is_prev:
            cv2.rectangle(panel, (tx - 1, ty - 1), (tx2, ty2), (255, 205, 70), 2, cv2.LINE_AA)
        elif is_cand:
            cv2.rectangle(panel, (tx - 1, ty - 1), (tx2, ty2), (0, 210, 255), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(panel, (tx, ty), (tx2 - 1, ty2 - 1), (48, 58, 72), 1, cv2.LINE_AA)

        # Small cyan dot on top-right if user taught a personal prototype for this sign
        if p_counts.get(lbl, 0) > 0:
            cv2.circle(panel, (tx2 - 7, ty + 7), 4, (0, 235, 255), -1, cv2.LINE_AA)

        strip_h = 13
        _fill_translucent_rect(panel, tx, ty2 - strip_h, tx2, ty2, (10, 13, 18), 0.78)
        l_col = (55, 245, 140) if is_active else ((255, 210, 80) if is_prev else (200, 210, 224))
        cv2.putText(panel, lbl[:8], (tx + 3, ty2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, l_col, 1, cv2.LINE_AA)

    return panel


def _render_minimal_cam_hud(
    frame: np.ndarray,
    *,
    fps: float,
    cam_fps: float,
    infer_fps: float,
    delegate_label: str,
    lighting_label: str,
    result: Optional[FrameTrackingResult],
    teach_banner: str = "",
    teach_col: Tuple[int, int, int] = (0, 230, 255),
) -> np.ndarray:
    """Draw compact FPS, sensor status, and hotkey overlays on the camera frame."""
    h, w = frame.shape[:2]

    pill_w, pill_h = 334, 30
    _fill_translucent_rect(frame, 10, 10, 10 + pill_w, 10 + pill_h, (14, 18, 24), 0.80)
    cv2.rectangle(frame, (10, 10), (10 + pill_w, 10 + pill_h), (60, 74, 92), 1, cv2.LINE_AA)
    inf_seg = f" | Trk:{infer_fps:4.1f}" if infer_fps > 0 else ""
    cam_seg = f"/{cam_fps:.0f}c" if cam_fps > 0 else ""
    txt = f"{fps:4.1f}{cam_seg} FPS{inf_seg} | {delegate_label} | L:{lighting_label}"
    cv2.putText(frame, txt, (18, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 235, 200), 1, cv2.LINE_AA)

    s_w, s_h = 112, 30
    sx = max(10 + pill_w + 8, w - s_w - 10)
    if sx + s_w <= w - 4:
        _fill_translucent_rect(frame, sx, 10, sx + s_w, 10 + s_h, (14, 18, 24), 0.80)
        cv2.rectangle(frame, (sx, 10), (sx + s_w, 10 + s_h), (60, 74, 92), 1, cv2.LINE_AA)
        l_on = result is not None and result.left_hand is not None
        r_on = result is not None and result.right_hand is not None
        f_on = result is not None and result.face is not None
        cv2.putText(frame, "L", (sx + 10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 210, 0) if l_on else (70, 80, 92), 1, cv2.LINE_AA)
        cv2.putText(frame, "R", (sx + 34, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (50, 150, 255) if r_on else (70, 80, 92), 1, cv2.LINE_AA)
        cv2.putText(frame, "FACE", (sx + 60, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 235, 130) if f_on else (70, 80, 92), 1, cv2.LINE_AA)

    if teach_banner:
        bw = min(440, w - 32)
        bx = (w - bw) // 2
        by = h - 70
        _fill_translucent_rect(frame, bx, by, bx + bw, by + 32, (14, 18, 24), 0.88)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + 32), teach_col, 2, cv2.LINE_AA)
        cv2.putText(frame, teach_banner, (bx + 14, by + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, teach_col, 1, cv2.LINE_AA)

    bar_h = 26
    _fill_translucent_rect(frame, 0, h - bar_h, w, h, (12, 15, 20), 0.80)
    keys = "Click Card: Preview | [T] Teach Sign | [L] Light | [F] Face | [H] Hands | [R] Clear | [Q] Quit"
    cv2.putText(frame, keys, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (175, 188, 205), 1, cv2.LINE_AA)
    return frame


def run_live_signs(
    *,
    assets_dir: Optional[str] = None,
    prototypes_path: str = "data/iraqi_signs/personal_templates.npz",
    camera_id: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: int = 60,
    inference_width: int = 480,
    face_cadence: int = 3,
    delegate: str = "auto",
    async_tracker: bool = True,
    anti_blur_mode: bool = False,
    enhance_lighting: bool = True,
    enable_face_tracking: bool = True,
    confirm_frames: int = 3,
    hold_ms: float = 2400.0,
    headless: bool = False,
    max_frames: Optional[int] = None,
) -> None:
    """Runs the 60 FPS Live Automatic Iraqi Sign-Card Viewer."""
    resolved_assets = Path(assets_dir) if assets_dir is not None else (Path(_project_root) / "assets" / "iraqi_signs")
    large_cards, thumb_cards = _load_card_assets(resolved_assets, _LIVE_SPECS)

    tracker = SignHandTracker(
        max_num_hands=2,
        enable_smoothing=True,
        inference_width=inference_width,
        enhance_lighting=enhance_lighting,
        delegate=delegate,  # type: ignore[arg-type]
        enable_face_tracking=enable_face_tracking,
        face_inference_width=256,
        face_cadence=max(1, int(face_cadence)),
        parallel_face_inference=True,
        non_blocking_face=True,
    )
    recognizer = IraqiSignRecognizer(
        confirm_frames=confirm_frames,
        hold_ms=hold_ms,
        prototypes_path=prototypes_path,
    )

    cam: Optional[ThreadedCamera] = None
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
        tracker.close()
        raise RuntimeError(f"Could not open camera {camera_id}: {exc}") from exc

    print(f"SignVision {__version__} - Live Iraqi Signs")
    print(f"Backend: {tracker.active_backend_name}/{tracker.active_delegate} | width={inference_width}px | face_cadence=1/{face_cadence}")
    print(f"Camera: #{camera_id} ({cam.actual_size[0]}x{cam.actual_size[1]} @ {cam.actual_fps:.0f} FPS) | cards={len(large_cards)}/12")

    can_display = not headless and (os.environ.get("DISPLAY") is not None or sys.platform == "win32")
    window_name = f"SignVision v{__version__} - Live Iraqi Signs"

    preview_label: Optional[str] = None
    preview_idx: int = 0
    cur_frame_h: int = height
    cur_frame_w: int = width
    sidebar_dirty: bool = True

    def _on_mouse(event: int, mx: int, my: int, _flags: int, _param: object) -> None:
        nonlocal preview_label, preview_idx, sidebar_dirty
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if mx < cur_frame_w:
            # Clicking camera clears manual preview back to pure auto
            preview_label = None
            sidebar_dirty = True
            return
        _, _, _, boxes = _compute_sidebar_grid_boxes(cur_frame_h, sidebar_x0=cur_frame_w)
        for idx_b, (x1, y1, x2, y2, lbl) in enumerate(boxes):
            if x1 <= mx <= x2 and y1 <= my <= y2:
                preview_label = None if preview_label == lbl else lbl
                preview_idx = idx_b
                sidebar_dirty = True
                print(f"-> Previewing card: {lbl} (press [T] while performing it to teach your personal style)")
                break

    if can_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, min(1400, max(984, width + _SIDEBAR_WIDTH)), min(800, max(540, height)))
        cv2.setMouseCallback(window_name, _on_mouse)

    worker: Optional[_AsyncLiveTracker] = None
    if async_tracker:
        worker = _AsyncLiveTracker(tracker)
        worker.start()

    show_hands = True
    show_face = enable_face_tracking
    lighting_label = "AUTO_GAMMA" if enhance_lighting else "OFF"
    delegate_label = tracker.active_delegate.upper()

    composite_buf: Optional[np.ndarray] = None
    cached_sidebar_key: Optional[Tuple[object, ...]] = None

    teach_target: Optional[str] = None
    teach_deadline: float = 0.0
    banner_msg: str = ""
    banner_col: Tuple[int, int, int] = (0, 230, 255)
    banner_until: float = 0.0

    last_consumed_idx = -1
    last_recognized_seq = 0
    last_state = LiveSignState(None, 0.0, None, 0.0, 0.0, False, {}, [])
    last_announced: Optional[str] = None

    fps_hist: List[float] = []
    last_t = time.perf_counter()
    frame_idx = 0

    try:
        while True:
            ok, frame_bgr, new_idx, frame_ts = cam.read_new_frame(
                last_consumed_index=last_consumed_idx, timeout=0.05
            )
            if not ok or frame_bgr is None:
                continue
            last_consumed_idx = new_idx
            frame_ts_ms = frame_ts * 1000.0

            result: Optional[FrameTrackingResult] = None
            infer_fps = 0.0
            is_fresh = False

            if worker is not None:
                worker.submit(frame_bgr, frame_ts_ms)
                result, latest_seq, infer_fps = worker.get_latest()
                if result is not None and latest_seq > last_recognized_seq:
                    last_recognized_seq = latest_seq
                    is_fresh = True
            else:
                result = tracker.process_frame(frame_bgr, timestamp_ms=frame_ts_ms)
                is_fresh = True

            now = time.perf_counter()

            if result is not None and is_fresh:
                last_state = recognizer.update(result)
                if last_state.active_sign != last_announced:
                    last_announced = last_state.active_sign
                    if last_announced is not None:
                        print(f"  [SIGN] {last_announced:10s} ({int(round(last_state.confidence * 100))}%)")

            # Check if an active 1.2s personal teaching capture just completed
            if teach_target is not None:
                rem = teach_deadline - now
                if rem > 0.0:
                    banner_msg = f"PERFORM '{teach_target}' NOW... {rem:0.1f}s"
                    banner_col = (0, 220, 255)
                    banner_until = now + 0.2
                else:
                    saved = recognizer.register_personal_prototype(teach_target)
                    if saved:
                        banner_msg = f"SAVED TEMPLATE FOR {teach_target}"
                        banner_col = (55, 245, 140)
                        print(f"[saved] template for {teach_target}: {recognizer.prototype_counts}")
                    else:
                        banner_msg = f"NO HAND SEEN FOR {teach_target}"
                        banner_col = (60, 90, 255)
                    banner_until = now + 1.6
                    teach_target = None
                    sidebar_dirty = True

            dt = now - last_t
            last_t = now
            fps_hist.append(1.0 / dt if dt > 0 else 0.0)
            if len(fps_hist) > 45:
                fps_hist.pop(0)
            avg_fps = sum(fps_hist) / len(fps_hist)

            if can_display:
                if result is not None and (show_hands or show_face):
                    canvas = tracker.draw_overlays(
                        frame_bgr,
                        result,
                        draw_hud=False,
                        draw_kinematics=False,
                        show_face=show_face,
                        show_hands=show_hands,
                        in_place=True,
                    )
                else:
                    canvas = frame_bgr

                active_banner = banner_msg if now < banner_until else ""
                canvas = _render_minimal_cam_hud(
                    canvas,
                    fps=avg_fps,
                    cam_fps=cam.hardware_fps,
                    infer_fps=infer_fps,
                    delegate_label=delegate_label,
                    lighting_label=lighting_label,
                    result=result,
                    teach_banner=active_banner,
                    teach_col=banner_col,
                )

                ch, cw = canvas.shape[:2]
                cur_frame_h, cur_frame_w = ch, cw
                if composite_buf is None or composite_buf.shape[0] != ch or composite_buf.shape[1] != cw + _SIDEBAR_WIDTH:
                    composite_buf = np.empty((ch, cw + _SIDEBAR_WIDTH, 3), dtype=np.uint8)
                    cached_sidebar_key = None
                np.copyto(composite_buf[:, :cw], canvas)

                conf_b = int(round(last_state.confidence * 20))
                prog_b = int(round(last_state.candidate_progress * 10))
                top_b = tuple((k, int(round(v * 20))) for k, v in last_state.top_candidates[:2])
                s_key = (
                    ch,
                    last_state.active_sign,
                    last_state.candidate_sign,
                    conf_b,
                    last_state.is_holding_last,
                    prog_b,
                    preview_label,
                    top_b,
                    sidebar_dirty,
                )
                if cached_sidebar_key != s_key:
                    sidebar_dirty = False
                    composite_buf[:, cw:] = _build_live_sidebar(
                        ch,
                        specs=_LIVE_SPECS,
                        state=last_state,
                        large_cards=large_cards,
                        thumb_cards=thumb_cards,
                        preview_label=preview_label,
                        proto_counts=recognizer.prototype_counts,
                    )
                    cached_sidebar_key = (
                        ch,
                        last_state.active_sign,
                        last_state.candidate_sign,
                        conf_b,
                        last_state.is_holding_last,
                        prog_b,
                        preview_label,
                        top_b,
                        False,
                    )

                cv2.imshow(window_name, composite_buf)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord("n"), ord("N")):
                    preview_idx = (preview_idx + 1) % len(_LIVE_SPECS)
                    preview_label = _LIVE_SPECS[preview_idx].label
                    sidebar_dirty = True
                elif key in (ord("p"), ord("P")):
                    preview_idx = (preview_idx - 1) % len(_LIVE_SPECS)
                    preview_label = _LIVE_SPECS[preview_idx].label
                    sidebar_dirty = True
                elif key in (ord("t"), ord("T")):
                    target_lbl = preview_label or last_state.active_sign or last_state.candidate_sign or _LIVE_SPECS[preview_idx].label
                    teach_target = target_lbl
                    teach_deadline = now + 1.3
                    print(f"-> Teaching personal style for '{target_lbl}' over next 1.3s...")
                elif key in (ord("x"), ord("X")):
                    target_lbl = preview_label or last_state.active_sign
                    recognizer.clear_personal_prototypes(target_lbl)
                    banner_msg = f"CLEARED TEMPLATES ({target_lbl or 'ALL'})"
                    banner_col = (255, 200, 80)
                    banner_until = now + 1.3
                    sidebar_dirty = True
                elif key in (ord("r"), ord("R")):
                    recognizer.reset()
                    preview_label = None
                    last_state = LiveSignState(None, 0.0, None, 0.0, 0.0, False, {}, [])
                    last_announced = None
                    sidebar_dirty = True
                elif key in (ord("l"), ord("L")):
                    lighting_label = tracker.cycle_lighting_mode()
                    print(f"-> Lighting: {lighting_label}")
                elif key in (ord("f"), ord("F")):
                    show_face = not show_face
                elif key in (ord("h"), ord("H")):
                    show_hands = not show_hands
                elif key in (ord("e"), ord("E")):
                    st = cam.set_anti_blur(not cam.anti_blur_mode)
                    print(f"-> Anti-Blur: {'ON' if st else 'OFF'}")
                elif key == ord("["):
                    print(f"-> Exposure: {cam.adjust_exposure(-20)}")
                elif key == ord("]"):
                    print(f"-> Exposure: {cam.adjust_exposure(+20)}")

            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break
    finally:
        if worker is not None:
            worker.stop()
        if cam is not None:
            cam.stop()
        tracker.close()
        if can_display:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Iraqi Sign Language viewer")
    parser.add_argument("--assets-dir", type=str, default=None, help="Directory containing <LABEL>.png sign cards")
    parser.add_argument("--prototypes", type=str, default="data/iraqi_signs/personal_templates.npz", help="Personal prototype cache path")
    parser.add_argument("--camera", type=int, default=0, help="Camera device ID (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Camera width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Camera height (default: 480)")
    parser.add_argument("--fps", type=int, default=60, help="Target camera FPS (default: 60)")
    parser.add_argument("--inference-width", type=int, default=480, help="Downscaled inference width (default: 480)")
    parser.add_argument("--face-cadence", type=int, default=3, help="FaceLandmarker cadence (default: 3)")
    parser.add_argument("--delegate", type=str, default="auto", choices=["auto", "gpu", "cpu"], help="MediaPipe delegate")
    parser.add_argument("--sync-tracker", action="store_true", help="Run tracker inline instead of async thread")
    parser.add_argument("--anti-blur", action="store_true", help="Enable fast-shutter exposure mode")
    parser.add_argument("--no-lighting", action="store_true", help="Start with Auto-Gamma lighting disabled")
    parser.add_argument("--no-face", action="store_true", help="Disable face tracking")
    parser.add_argument("--confirm-frames", type=int, default=3, help="Consistent frames needed to switch sign card")
    parser.add_argument("--hold-ms", type=float, default=2400.0, help="How long to hold last detected sign card (ms)")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument("--frames", type=int, default=None, help="Stop after N frames")

    args = parser.parse_args()
    run_live_signs(
        assets_dir=args.assets_dir,
        prototypes_path=args.prototypes,
        camera_id=args.camera,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        inference_width=args.inference_width,
        face_cadence=args.face_cadence,
        delegate=args.delegate,
        async_tracker=not args.sync_tracker,
        anti_blur_mode=args.anti_blur,
        enhance_lighting=not args.no_lighting,
        enable_face_tracking=not args.no_face,
        confirm_frames=args.confirm_frames,
        hold_ms=args.hold_ms,
        headless=args.headless,
        max_frames=args.frames,
    )


if __name__ == "__main__":
    main()
