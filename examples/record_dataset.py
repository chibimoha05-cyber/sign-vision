#!/usr/bin/env python3
"""Dataset recorder for static CSV and dynamic sequence (.npz) sign language capture.

Supports two recording modes built on the frozen v3_154 symmetric feature contract:
  - static: appends single-frame 154-D vectors to a validated CSV + JSON manifest.
  - sequence: captures fixed-length temporal clips (T, 154) as compressed .npz archives.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
from typing import Literal, Optional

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
from sign_vision.engine import SignHandTracker
from sign_vision.schema import SCHEMA_VERSION, TOTAL_FEATURE_DIM, FrameTrackingResult
from sign_vision.translation.dataset import (
    REST_LABEL,
    SequenceDatasetStore,
    StaticDatasetStore,
    build_static_csv_header,
)


def build_csv_header() -> list[str]:
    """Generates canonical v4_182 CSV header for static dataset recording."""
    return build_static_csv_header(TOTAL_FEATURE_DIM)


def _synthetic_feature_for_label(label: str, sample_idx: int) -> np.ndarray:
    """Produces a deterministic, class-separable 182-D vector for synthetic CI tests."""
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    seed_class = int.from_bytes(digest[:4], "little") % (2**31 - 1)
    rng_class = np.random.default_rng(seed_class)
    rng_noise = np.random.default_rng(seed_class + sample_idx + 1)

    vec = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
    if label == REST_LABEL:
        vec[1] = 1.0
        base = np.full(76, 0.05, dtype=np.float32)
        vec[78:154] = np.clip(base + rng_noise.normal(0.0, 0.015, size=76), -1.0, 1.0)
        return vec

    vec[1] = 1.0
    prototype = rng_class.uniform(-0.6, 0.6, size=76).astype(np.float32)
    prototype[0:3] = 0.0
    prototype[63:68] = rng_class.uniform(0.1, 0.9, size=5).astype(np.float32)
    prototype[68:72] = rng_class.uniform(0.05, 0.6, size=4).astype(np.float32)
    prototype[72:76] = rng_class.uniform(0.05, 0.8, size=4).astype(np.float32)
    noise = rng_noise.normal(0.0, 0.02, size=76).astype(np.float32)
    noise[0:3] = 0.0
    vec[78:154] = np.clip(prototype + noise, -1.0, 1.0)
    if TOTAL_FEATURE_DIM >= 182:
        vec[154] = 1.0
        vec[165:175] = np.clip(rng_class.uniform(0.05, 1.5, size=10).astype(np.float32) + rng_noise.normal(0.0, 0.02, size=10).astype(np.float32), -4.0, 4.0)
        vec[175:182] = np.clip(rng_class.uniform(0.0, 0.4, size=7).astype(np.float32), -1.0, 1.0)
    return vec


def _make_synthetic_frame(width: int, height: int, frame_idx: int) -> np.ndarray:
    frame_bgr = np.zeros((height, width, 3), dtype=np.uint8)
    t = frame_idx * 0.1
    cx = int(width * 0.5 + np.sin(t) * 30)
    cy = int(height * 0.5)
    cv2.circle(frame_bgr, (cx, cy), 60, (200, 200, 200), -1)
    return frame_bgr


def _draw_countdown(annotated: np.ndarray, title: str, remaining: float) -> None:
    h, w = annotated.shape[:2]
    cx, cy = w // 2, h // 2
    overlay = annotated.copy()
    cv2.rectangle(overlay, (cx - 250, cy - 80), (cx + 250, cy + 80), (10, 10, 15), -1)
    cv2.addWeighted(overlay, 0.8, annotated, 0.2, 0, annotated)
    cv2.putText(annotated, title, (cx - 200, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(
        annotated,
        f"Starting in {remaining:3.1f}s...",
        (cx - 150, cy + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _draw_rec_banner(
    annotated: np.ndarray,
    title: str,
    current: int,
    total: int,
    has_hand: bool,
    paused: bool = False,
) -> None:
    rx, ry, rw, rh = 16, 16, 440, 95
    overlay = annotated.copy()
    cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (15, 18, 22), -1)
    cv2.addWeighted(overlay, 0.85, annotated, 0.15, 0, annotated)
    border_col = (180, 160, 40) if paused else (40, 60, 220)
    cv2.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), border_col, 2, cv2.LINE_AA)

    pulse = int(255 * (0.6 + 0.4 * np.sin(time.time() * 6.0)))
    dot_col = (180, 180, 60) if paused else (30, 30, pulse)
    cv2.circle(annotated, (rx + 24, ry + 28), 8, dot_col, -1, cv2.LINE_AA)

    cv2.putText(
        annotated,
        f"{title} ({current}/{total})",
        (rx + 42, ry + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    bar_w = rw - 40
    bar_filled = int(bar_w * (current / max(1, total)))
    cv2.rectangle(annotated, (rx + 20, ry + 52), (rx + 20 + bar_w, ry + 66), (40, 45, 55), -1)
    cv2.rectangle(annotated, (rx + 20, ry + 52), (rx + 20 + bar_filled, ry + 66), (0, 220, 120), -1)

    if paused:
        status_txt, status_col = "PAUSED - Press SPACE to resume", (0, 220, 255)
    elif has_hand:
        status_txt, status_col = "Capturing hand pose... [SPACE=Pause, Q=Quit]", (0, 255, 150)
    else:
        status_txt, status_col = "WAITING: Place hand in frame", (60, 120, 255)

    cv2.putText(annotated, status_txt, (rx + 20, ry + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.40, status_col, 1, cv2.LINE_AA)


def record_static_dataset(
    label: str,
    samples_needed: int = 120,
    output_path: str = "data/static/signs.csv",
    camera_id: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: int = 30,
    countdown_sec: float = 3.0,
    allow_no_hand: bool = False,
    anti_blur_mode: bool = False,
    max_num_hands: int = 2,
    enable_face_tracking: bool = True,
    preferred_backend: str = "auto",
    synthetic: bool = False,
    headless: bool = False,
) -> Path:
    """Records single-frame 182-D sign samples into a validated CSV + manifest."""
    effective_allow_no_hand = allow_no_hand or (label == REST_LABEL)
    store = StaticDatasetStore(output_path)

    print("=" * 70)
    print(f"  SIGNVISION v{__version__} - STATIC DATASET RECORDER ({SCHEMA_VERSION})")
    print("=" * 70)
    print(f"Target Sign Label:   '{label}'")
    print(f"Target Sample Count: {samples_needed} frames")
    print(f"Destination CSV:     {store.csv_path.resolve()}")
    print(f"Allow No-Hand:       {effective_allow_no_hand} | Max Hands: {max_num_hands} | Face: {enable_face_tracking} | Anti-Blur: {anti_blur_mode}")
    print(f"Mode:                {'SYNTHETIC TEST' if synthetic else f'CAMERA {camera_id}'}")
    print("-" * 70)

    tracker = SignHandTracker(
        max_num_hands=max_num_hands,
        enable_smoothing=True,
        enable_face_tracking=enable_face_tracking,
        preferred_backend=preferred_backend,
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

    can_display = not headless and (os.environ.get("DISPLAY") is not None or sys.platform == "win32")
    window_name = f"SignVision Static Recorder - '{label}'"
    if can_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, min(1280, width), min(720, height))

    collected_samples = 0
    eff_countdown = 0.0 if (synthetic and headless) else countdown_sec
    state = "COUNTDOWN" if eff_countdown > 0 else "RECORDING"
    countdown_end = time.time() + eff_countdown
    frame_idx = 0
    last_consumed_idx = -1

    try:
        with store:
            while collected_samples < samples_needed:
                now = time.time()
                frame_ts_ms: Optional[float] = None

                if synthetic:
                    frame_bgr = _make_synthetic_frame(width, height, frame_idx)
                else:
                    assert cam is not None
                    ok, frame_bgr, new_idx, frame_ts = cam.read_new_frame(
                        last_consumed_index=last_consumed_idx, timeout=0.2
                    )
                    if not ok or frame_bgr is None:
                        continue
                    last_consumed_idx = new_idx
                    frame_ts_ms = frame_ts * 1000.0

                result: FrameTrackingResult = tracker.process_frame(frame_bgr, timestamp_ms=frame_ts_ms)
                annotated = tracker.draw_overlays(frame_bgr, result, draw_hud=False) if can_display else frame_bgr

                if state == "COUNTDOWN":
                    remaining = max(0.0, countdown_end - now)
                    if remaining <= 0.0:
                        state = "RECORDING"
                    elif can_display:
                        _draw_countdown(annotated, f"GET READY: '{label}'", remaining)

                elif state == "RECORDING":
                    if result.has_any_hand or effective_allow_no_hand or synthetic:
                        if synthetic and not result.has_any_hand:
                            vec = _synthetic_feature_for_label(label, collected_samples)
                        else:
                            vec = result.feature_vector

                        saved = store.append_sample(
                            label=label,
                            feature_vector=vec,
                            timestamp_ms=result.timestamp_ms,
                            backend=result.active_backend,
                            allow_no_hand=effective_allow_no_hand or synthetic,
                        )
                        if saved:
                            collected_samples += 1

                    if can_display:
                        _draw_rec_banner(
                            annotated,
                            f"STATIC: '{label}'",
                            collected_samples,
                            samples_needed,
                            has_hand=result.has_any_hand or effective_allow_no_hand,
                        )

                elif state == "PAUSED" and can_display:
                    _draw_rec_banner(
                        annotated,
                        f"STATIC: '{label}'",
                        collected_samples,
                        samples_needed,
                        has_hand=result.has_any_hand,
                        paused=True,
                    )

                frame_idx += 1

                if can_display:
                    cv2.imshow(window_name, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        print("\nRecording cancelled by user.")
                        break
                    elif key == 32:
                        state = "PAUSED" if state == "RECORDING" else "RECORDING"
                        print(f"Recording state: {state}")
                    elif key in (ord("e"), ord("E")) and cam is not None:
                        new_state = cam.set_anti_blur(not cam.anti_blur_mode)
                        print(f"Toggled Anti-Blur: {'ENABLED' if new_state else 'DISABLED'}")
                    elif key == ord("[") and cam is not None:
                        print(f"Exposure Decreased: {cam.adjust_exposure(-20)}")
                    elif key == ord("]") and cam is not None:
                        print(f"Exposure Increased: {cam.adjust_exposure(+20)}")
    finally:
        if cam is not None:
            cam.stop()
        tracker.close()
        if can_display:
            cv2.destroyAllWindows()

    print("\n" + "=" * 70)
    print(f"  STATIC RECORDING COMPLETE: {collected_samples} samples for '{label}'")
    print(f"  CSV:      {store.csv_path.resolve()}")
    print(f"  Manifest: {store.manifest_path.resolve()}")
    print("=" * 70)
    return store.csv_path


def record_sequence_dataset(
    label: str,
    clips_needed: int = 20,
    seq_len: int = 30,
    output_dir: str = "data/sequences",
    camera_id: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: int = 30,
    countdown_sec: float = 3.0,
    anti_blur_mode: bool = False,
    max_num_hands: int = 2,
    enable_face_tracking: bool = True,
    preferred_backend: str = "auto",
    synthetic: bool = False,
    headless: bool = False,
) -> Path:
    """Records fixed-length dynamic sign clips `(seq_len, 182)` into compressed `.npz` archives."""
    store = SequenceDatasetStore(output_dir)

    print("=" * 70)
    print(f"  SIGNVISION v{__version__} - DYNAMIC SEQUENCE RECORDER ({SCHEMA_VERSION})")
    print("=" * 70)
    print(f"Target Sign Label:   '{label}'")
    print(f"Target Clips:        {clips_needed} clips x {seq_len} frames")
    print(f"Destination Dir:     {store.root_dir.resolve()}")
    print(f"Max Hands:           {max_num_hands} | Face: {enable_face_tracking} | Anti-Blur: {anti_blur_mode}")
    print(f"Mode:                {'SYNTHETIC TEST' if synthetic else f'CAMERA {camera_id}'}")
    print("-" * 70)

    tracker = SignHandTracker(
        max_num_hands=max_num_hands,
        enable_smoothing=True,
        enable_face_tracking=enable_face_tracking,
        preferred_backend=preferred_backend,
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

    can_display = not headless and (os.environ.get("DISPLAY") is not None or sys.platform == "win32")
    window_name = f"SignVision Sequence Recorder - '{label}'"
    if can_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, min(1280, width), min(720, height))

    eff_countdown = 0.0 if (synthetic and headless) else countdown_sec
    recorded_clips = 0
    frame_idx = 0
    last_consumed_idx = -1

    try:
        while recorded_clips < clips_needed:
            clip_frames: list[np.ndarray] = []
            clip_timestamps: list[float] = []
            state = "COUNTDOWN" if eff_countdown > 0 else "RECORDING"
            countdown_end = time.time() + eff_countdown
            clip_start_wall = time.perf_counter()
            cancelled = False

            while len(clip_frames) < seq_len:
                now = time.time()
                frame_ts_ms: Optional[float] = None

                if synthetic:
                    frame_bgr = _make_synthetic_frame(width, height, frame_idx)
                else:
                    assert cam is not None
                    ok, frame_bgr, new_idx, frame_ts = cam.read_new_frame(
                        last_consumed_index=last_consumed_idx, timeout=0.2
                    )
                    if not ok or frame_bgr is None:
                        continue
                    last_consumed_idx = new_idx
                    frame_ts_ms = frame_ts * 1000.0

                result: FrameTrackingResult = tracker.process_frame(frame_bgr, timestamp_ms=frame_ts_ms)
                annotated = tracker.draw_overlays(frame_bgr, result, draw_hud=False) if can_display else frame_bgr

                if state == "COUNTDOWN":
                    remaining = max(0.0, countdown_end - now)
                    if remaining <= 0.0:
                        state = "RECORDING"
                        clip_start_wall = time.perf_counter()
                    elif can_display:
                        _draw_countdown(annotated, f"CLIP {recorded_clips + 1}/{clips_needed}: '{label}'", remaining)

                elif state == "RECORDING":
                    if synthetic and not result.has_any_hand:
                        vec = _synthetic_feature_for_label(label, recorded_clips * seq_len + len(clip_frames))
                    else:
                        vec = result.feature_vector
                    clip_frames.append(vec.copy())
                    clip_timestamps.append(result.timestamp_ms)

                    if can_display:
                        _draw_rec_banner(
                            annotated,
                            f"CLIP {recorded_clips + 1}/{clips_needed} '{label}'",
                            len(clip_frames),
                            seq_len,
                            has_hand=result.has_any_hand or synthetic,
                        )

                frame_idx += 1

                if can_display:
                    cv2.imshow(window_name, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        print("\nSequence recording cancelled by user.")
                        cancelled = True
                        break
                    elif key in (ord("e"), ord("E")) and cam is not None:
                        new_state = cam.set_anti_blur(not cam.anti_blur_mode)
                        print(f"Toggled Anti-Blur: {'ENABLED' if new_state else 'DISABLED'}")
                    elif key == ord("[") and cam is not None:
                        print(f"Exposure Decreased: {cam.adjust_exposure(-20)}")
                    elif key == ord("]") and cam is not None:
                        print(f"Exposure Increased: {cam.adjust_exposure(+20)}")

            if cancelled:
                break

            elapsed = max(1e-3, time.perf_counter() - clip_start_wall)
            measured_fps = float(len(clip_frames) / elapsed) if not synthetic else 30.0
            clip_arr = np.stack(clip_frames, axis=0).astype(np.float32)
            ts_arr = np.asarray(clip_timestamps, dtype=np.float64)
            saved_path = store.save_clip(
                label=label,
                frames=clip_arr,
                timestamps_ms=ts_arr,
                backend=tracker.active_backend_name,
                recorded_fps=measured_fps,
            )
            recorded_clips += 1
            print(f"  [Clip {recorded_clips}/{clips_needed}] Saved {saved_path.name} shape={clip_arr.shape}")
    finally:
        if cam is not None:
            cam.stop()
        tracker.close()
        if can_display:
            cv2.destroyAllWindows()

    print("\n" + "=" * 70)
    print(f"  SEQUENCE RECORDING COMPLETE: {recorded_clips} clips saved for '{label}'")
    print(f"  Output Dir: {store.root_dir.resolve()}")
    print("=" * 70)
    return store.root_dir


def record_dataset(
    label: str,
    samples_needed: int = 120,
    output_path: str = "data/static/signs.csv",
    camera_id: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: int = 30,
    countdown_sec: float = 3.0,
    synthetic: bool = False,
    headless: bool = False,
    mode: Literal["static", "sequence"] = "static",
    clips: int = 20,
    seq_len: int = 30,
    output_dir: str = "data/sequences",
    allow_no_hand: bool = False,
    anti_blur_mode: bool = False,
    max_num_hands: int = 2,
    enable_face_tracking: bool = True,
    preferred_backend: str = "auto",
) -> Path:
    """Dispatcher supporting both static CSV and dynamic sequence `.npz` dataset capture."""
    if mode == "sequence":
        return record_sequence_dataset(
            label=label,
            clips_needed=clips,
            seq_len=seq_len,
            output_dir=output_dir,
            camera_id=camera_id,
            width=width,
            height=height,
            target_fps=target_fps,
            countdown_sec=countdown_sec,
            anti_blur_mode=anti_blur_mode,
            max_num_hands=max_num_hands,
            enable_face_tracking=enable_face_tracking,
            preferred_backend=preferred_backend,
            synthetic=synthetic,
            headless=headless,
        )
    return record_static_dataset(
        label=label,
        samples_needed=samples_needed,
        output_path=output_path,
        camera_id=camera_id,
        width=width,
        height=height,
        target_fps=target_fps,
        countdown_sec=countdown_sec,
        allow_no_hand=allow_no_hand,
        anti_blur_mode=anti_blur_mode,
        max_num_hands=max_num_hands,
        enable_face_tracking=enable_face_tracking,
        preferred_backend=preferred_backend,
        synthetic=synthetic,
        headless=headless,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SignVision Static & Sequence Dataset Recorder")
    parser.add_argument("--mode", type=str, default="static", choices=["static", "sequence"], help="Recording mode")
    parser.add_argument("--label", type=str, required=True, help="Sign name / label (e.g., 'HELLO', 'مرحباً', '_REST_')")
    parser.add_argument("--samples", type=int, default=120, help="Samples to capture in static mode (default: 120)")
    parser.add_argument("--output", type=str, default="data/static/signs.csv", help="CSV path for static mode")
    parser.add_argument("--clips", type=int, default=20, help="Number of clips in sequence mode (default: 20)")
    parser.add_argument("--seq-len", type=int, default=30, help="Frames per clip in sequence mode (default: 30)")
    parser.add_argument("--output-dir", type=str, default="data/sequences", help="Root dir for sequence mode")
    parser.add_argument("--allow-no-hand", action="store_true", help="Allow recording frames with zero detected hands")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device ID (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Frame width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Frame height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Target capture FPS (default: 30)")
    parser.add_argument("--max-hands", type=int, default=2, choices=[1, 2], help="Maximum hands to track (default: 2)")
    parser.add_argument("--no-face", action="store_true", help="Disable facial landmarks and hand-to-face tracking")
    parser.add_argument("--anti-blur", action="store_true", help="Enable manual fast-shutter exposure on Linux")
    parser.add_argument("--delay", type=float, default=3.0, help="Countdown seconds before capture (default: 3.0)")
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "tasks", "solutions", "mediapipe", "rtmpose"],
        help="Preferred tracking backend",
    )
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic samples for automated testing")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI window")

    args = parser.parse_args()

    record_dataset(
        label=args.label,
        samples_needed=args.samples,
        output_path=args.output,
        camera_id=args.camera,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        countdown_sec=args.delay,
        synthetic=args.synthetic,
        headless=args.headless,
        mode=args.mode,
        clips=args.clips,
        seq_len=args.seq_len,
        output_dir=args.output_dir,
        allow_no_hand=args.allow_no_hand,
        anti_blur_mode=args.anti_blur,
        max_num_hands=args.max_hands,
        enable_face_tracking=not args.no_face,
        preferred_backend=args.backend,
    )


if __name__ == "__main__":
    main()
