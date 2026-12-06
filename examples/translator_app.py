#!/usr/bin/env python3
"""Real-time Sign Language Translator Preview Application.

Connects ThreadedCamera, SignHandTracker, StaticSignClassifier, TemporalSignDecoder,
SentenceBuilder, and an optional non-blocking SpeechHook into a clean captioning
interface with UTF-8 / Arabic font rendering support via Pillow.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal, Optional, Tuple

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
        import sklearn  # noqa: F401
    except ImportError:
        os.environ["_SIGN_VISION_TRAMPOLINE"] = "1"
        os.execv(_venv_python, [_venv_python] + sys.argv)

import cv2
import numpy as np

sys.path.insert(0, os.path.join(_project_root, "src"))

from sign_vision import __version__
from sign_vision.capture import ThreadedCamera
from sign_vision.engine import SignHandTracker
from sign_vision.schema import SCHEMA_VERSION, TOTAL_FEATURE_DIM
from sign_vision.translation.classifier import SignPrediction, StaticSignClassifier
from sign_vision.translation.dataset import REST_LABEL
from sign_vision.translation.decoder import DecoderEvent, SentenceBuilder, SpeechHook, TemporalSignDecoder

_FONT_CANDIDATES = (
    "/usr/share/fonts/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)

_CACHED_FONT_PATH: Optional[str] = None
_FONT_SEARCHED: bool = False
_FONT_CACHE: dict[Tuple[Optional[str], int], Any] = {}
_TEXT_LAYER_CACHE: dict[Tuple[str, Tuple[int, int, int], int, int], Tuple[np.ndarray, np.ndarray]] = {}
_TEXT_CACHE_MAX = 64


def _find_unicode_font() -> Optional[str]:
    global _CACHED_FONT_PATH, _FONT_SEARCHED
    if _FONT_SEARCHED:
        return _CACHED_FONT_PATH
    _FONT_SEARCHED = True
    for candidate in _FONT_CANDIDATES:
        if os.path.exists(candidate):
            _CACHED_FONT_PATH = candidate
            return candidate
    return None


def _get_unicode_font(font_size: int) -> Any:
    """Returns a cached PIL ImageFont instance to avoid per-frame disk I/O."""
    from PIL import ImageFont

    font_path = _find_unicode_font()
    key = (font_path, int(font_size))
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached

    if font_path is not None:
        font = ImageFont.truetype(font_path, size=int(font_size))
    else:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _render_unicode_layer(
    text: str,
    color_bgr: Tuple[int, int, int],
    font_size: int,
    max_width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Renders a UTF-8/Arabic text string to a cached tight (BGR, alpha_f32) overlay."""
    key = (text, color_bgr, int(font_size), int(max_width))
    cached = _TEXT_LAYER_CACHE.get(key)
    if cached is not None:
        return cached

    from PIL import Image, ImageDraw

    font = _get_unicode_font(font_size)
    bbox = font.getbbox(text)
    text_w = min(max_width, max(1, int(bbox[2] - min(0, bbox[0])) + 8))
    text_h = max(1, int(bbox[3] - min(0, bbox[1])) + 8)

    pil_mask = Image.new("L", (text_w, text_h), 0)
    draw = ImageDraw.Draw(pil_mask)
    draw.text((max(0, -bbox[0]) + 2, max(0, -bbox[1]) + 2), text, fill=255, font=font)

    alpha = (np.asarray(pil_mask, dtype=np.float32) / 255.0)[:, :, np.newaxis]
    bgr_color = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3)

    if len(_TEXT_LAYER_CACHE) >= _TEXT_CACHE_MAX:
        _TEXT_LAYER_CACHE.clear()
    _TEXT_LAYER_CACHE[key] = (bgr_color, alpha)
    return bgr_color, alpha


def _blit_unicode_text(
    roi_bgr: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color_bgr: Tuple[int, int, int],
    font_size: int,
) -> None:
    """Blends a cached Unicode text layer directly onto the caption bar ROI."""
    if not text:
        return
    roi_h, roi_w = roi_bgr.shape[:2]
    x0, y0 = origin
    if x0 >= roi_w or y0 >= roi_h:
        return
    bgr_color, alpha = _render_unicode_layer(text, color_bgr, font_size, max_width=roi_w - x0)
    th, tw = alpha.shape[:2]
    ph = min(th, roi_h - y0)
    pw = min(tw, roi_w - x0)
    if ph <= 0 or pw <= 0:
        return

    patch = roi_bgr[y0 : y0 + ph, x0 : x0 + pw]
    a = alpha[:ph, :pw]
    blended = patch.astype(np.float32) * (1.0 - a) + bgr_color * a
    roi_bgr[y0 : y0 + ph, x0 : x0 + pw] = blended.astype(np.uint8)


def _draw_ascii_text(
    frame_bgr: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color_bgr: Tuple[int, int, int] = (255, 255, 255),
    font_size: int = 24,
) -> None:
    if not text:
        return
    scale = max(0.4, font_size / 36.0)
    thickness = 2 if font_size >= 22 else 1
    cv2.putText(
        frame_bgr,
        text,
        (origin[0], origin[1] + int(font_size * 0.85)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color_bgr,
        thickness,
        cv2.LINE_AA,
    )


def render_translator_caption_bar(
    frame_bgr: np.ndarray,
    event: DecoderEvent,
    sentence_text: str,
    fps: float,
    latency_ms: float,
    face_status: Optional[str] = None,
) -> np.ndarray:
    """Renders a clean bottom caption bar using OpenCV for ASCII and single-ROI Pillow for UTF-8/Arabic."""
    h, w = frame_bgr.shape[:2]
    bar_h = min(112, h)
    y0 = max(0, h - bar_h)

    roi = frame_bgr[y0:h, 0:w]
    bg = np.full_like(roi, (16, 19, 24))
    cv2.addWeighted(bg, 0.86, roi, 0.14, 0, roi)
    cv2.line(roi, (0, 0), (w, 0), (65, 80, 95), 1, cv2.LINE_AA)

    cand_label = event.candidate_label or "Listening..."
    conf_pct = int(round(event.candidate_confidence * 100))
    badge_text = f"{cand_label} ({conf_pct}%)" if event.candidate_label else "Listening..."

    state_colors = {
        "IDLE": (150, 160, 175),
        "HOLDING": (0, 215, 255),
        "COMMITTED": (0, 245, 130),
        "COOLDOWN": (120, 200, 150),
    }
    badge_col = state_colors.get(event.state, (200, 200, 200))

    prog_x, prog_y, prog_w, prog_h = 16, 38, min(280, w - 32), 8
    cv2.rectangle(roi, (prog_x, prog_y), (prog_x + prog_w, prog_y + prog_h), (45, 52, 64), -1)
    fill_w = int(round(prog_w * np.clip(event.candidate_progress, 0.0, 1.0)))
    if fill_w > 0:
        cv2.rectangle(roi, (prog_x, prog_y), (prog_x + fill_w, prog_y + prog_h), badge_col, -1)

    face_seg = f" | {face_status}" if face_status else ""
    telemetry = f"{fps:4.1f} FPS | {latency_ms:4.1f}ms{face_seg} | [F]ace [H]ands [C]lr [Q]uit"
    cv2.putText(
        roi,
        telemetry,
        (max(16, w - 450), 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (145, 155, 168),
        1,
        cv2.LINE_AA,
    )

    display_sentence = sentence_text if sentence_text else "Sign a gesture to begin translating..."
    sent_color = (245, 248, 252) if sentence_text else (120, 130, 145)

    if badge_text.isascii():
        _draw_ascii_text(roi, badge_text, (16, 8), color_bgr=badge_col, font_size=20)
    else:
        try:
            _blit_unicode_text(roi, badge_text, (16, 8), color_bgr=badge_col, font_size=20)
        except Exception:
            _draw_ascii_text(
                roi,
                badge_text.encode("ascii", errors="replace").decode("ascii"),
                (16, 8),
                color_bgr=badge_col,
                font_size=20,
            )

    if display_sentence.isascii():
        _draw_ascii_text(roi, display_sentence, (16, 56), color_bgr=sent_color, font_size=26)
    else:
        try:
            _blit_unicode_text(roi, display_sentence, (16, 56), color_bgr=sent_color, font_size=26)
        except Exception:
            _draw_ascii_text(
                roi,
                display_sentence.encode("ascii", errors="replace").decode("ascii"),
                (16, 56),
                color_bgr=sent_color,
                font_size=26,
            )
    return frame_bgr


def _build_demo_synthetic_classifier(trained_backend: str = "tasks") -> Tuple[StaticSignClassifier, dict[str, np.ndarray]]:
    """Trains a fast temporary synthetic classifier for --demo-synthetic without --model."""
    rng = np.random.default_rng(7)
    labels = ["HELLO", "THANKS", REST_LABEL]
    prototypes: dict[str, np.ndarray] = {}
    X_list = []
    y_list = []

    for idx, lbl in enumerate(labels):
        proto = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
        proto[1] = 1.0
        if lbl == REST_LABEL:
            proto[78:154] = 0.02
        else:
            proto[78:154] = rng.uniform(-0.5, 0.5, size=76).astype(np.float32) + (idx + 1) * 0.45
            proto[78:81] = 0.0
        prototypes[lbl] = proto

        for _ in range(25):
            sample = proto.copy()
            sample[78:154] += rng.normal(0.0, 0.02, size=76).astype(np.float32)
            sample[78:81] = 0.0
            X_list.append(sample)
            y_list.append(lbl)

    clf = StaticSignClassifier()
    clf.fit(np.stack(X_list), y_list, model_type="rf", trained_backend=trained_backend)
    return clf, prototypes


def run_translator(
    model_dir: Optional[str] = None,
    camera_id: int = 0,
    width: int = 640,
    height: int = 480,
    target_fps: int = 30,
    preferred_backend: str = "auto",
    allow_backend_mismatch: bool = False,
    anti_blur_mode: bool = False,
    max_num_hands: int = 2,
    enable_face_tracking: bool = True,
    sentence_mode: Literal["word", "letter"] = "word",
    min_confidence: float = 0.72,
    hold_frames: int = 6,
    release_frames: int = 4,
    enable_speech: bool = False,
    demo_synthetic: bool = False,
    max_frames: Optional[int] = None,
    headless: bool = False,
) -> str:
    """Runs the live or synthetic real-time Sign Language Translator loop."""
    print("=" * 70)
    print(f"  SIGNVISION v{__version__} - REAL-TIME SIGN LANGUAGE TRANSLATOR ({SCHEMA_VERSION})")
    print("=" * 70)

    tracker = SignHandTracker(
        max_num_hands=max_num_hands,
        enable_smoothing=True,
        inference_width=width,
        preferred_backend=preferred_backend,
        enable_face_tracking=enable_face_tracking,
    )

    synthetic_prototypes: Optional[dict[str, np.ndarray]] = None
    if model_dir is not None:
        classifier = StaticSignClassifier.load(model_dir)
        classifier.validate_runtime_compatibility(
            tracker.active_backend_name,
            feature_dim=TOTAL_FEATURE_DIM,
            schema_version=SCHEMA_VERSION,
            allow_backend_mismatch=allow_backend_mismatch,
        )
        print(
            f"Loaded Classifier: {Path(model_dir).resolve()} "
            f"(type={classifier.metadata.get('model_type')}, labels={classifier.labels})"
        )
    elif demo_synthetic:
        classifier, synthetic_prototypes = _build_demo_synthetic_classifier(tracker.active_backend_name)
        print(f"Initialized Temporary Demo Classifier (labels={classifier.labels})")
    else:
        tracker.close()
        raise ValueError("Provide --model <dir> or run with --demo-synthetic.")

    decoder = TemporalSignDecoder(
        min_confidence=min_confidence,
        min_hold_frames=hold_frames,
        release_frames=release_frames,
    )
    builder = SentenceBuilder(mode=sentence_mode)
    speech = SpeechHook(enabled=enable_speech)
    speech.start()

    cam: Optional[ThreadedCamera] = None
    if not demo_synthetic:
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
            print(f"Warning: Could not open camera {camera_id} ({exc}). Switching to synthetic demo mode.")
            demo_synthetic = True

    can_display = not headless and (os.environ.get("DISPLAY") is not None or sys.platform == "win32")
    window_name = f"SignVision v{__version__} - Live Sign Language Translator"
    if can_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, min(1280, max(640, width)), min(720, max(480, height)))

    show_hands = True
    show_face = enable_face_tracking
    frame_idx = 0
    last_consumed_idx = -1
    fps_hist: list[float] = []
    lat_hist: list[float] = []
    committed_tokens: list[str] = []
    last_t = time.perf_counter()

    non_rest_labels = [lbl for lbl in classifier.labels if lbl != REST_LABEL]
    if demo_synthetic and synthetic_prototypes is None and non_rest_labels:
        import hashlib

        def _synth_vec(lbl: str) -> np.ndarray:
            digest = hashlib.sha256(lbl.encode("utf-8")).digest()
            seed_cls = int.from_bytes(digest[:4], "little") % (2**31 - 1)
            rng_cls = np.random.default_rng(seed_cls)
            vec_out = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
            vec_out[1] = 1.0
            if lbl == REST_LABEL:
                vec_out[78:154] = 0.05
                return vec_out
            proto = rng_cls.uniform(-0.6, 0.6, size=76).astype(np.float32)
            proto[0:3] = 0.0
            proto[63:68] = rng_cls.uniform(0.1, 0.9, size=5).astype(np.float32)
            proto[68:72] = rng_cls.uniform(0.05, 0.6, size=4).astype(np.float32)
            proto[72:76] = rng_cls.uniform(0.05, 0.8, size=4).astype(np.float32)
            vec_out[78:154] = np.clip(proto, -1.0, 1.0)
            if TOTAL_FEATURE_DIM >= 182:
                vec_out[154] = 1.0
                vec_out[165:175] = np.clip(rng_cls.uniform(0.05, 1.5, size=10).astype(np.float32), -4.0, 4.0)
                vec_out[175:182] = np.clip(rng_cls.uniform(0.0, 0.4, size=7).astype(np.float32), -1.0, 1.0)
            return vec_out

        synthetic_prototypes = {lbl: _synth_vec(lbl) for lbl in non_rest_labels + [REST_LABEL]}

    try:
        while True:
            frame_ts_ms: Optional[float] = None
            if demo_synthetic:
                frame_bgr = np.full((height, width, 3), (24, 28, 36), dtype=np.uint8)
            else:
                assert cam is not None
                ok, frame_bgr, new_idx, frame_ts = cam.read_new_frame(
                    last_consumed_index=last_consumed_idx, timeout=0.2
                )
                if not ok or frame_bgr is None:
                    continue
                last_consumed_idx = new_idx
                frame_ts_ms = frame_ts * 1000.0

            track_res = tracker.process_frame(frame_bgr, timestamp_ms=frame_ts_ms)

            if demo_synthetic and not track_res.has_any_hand and synthetic_prototypes and non_rest_labels:
                cycle = 24
                slot = (frame_idx // cycle) % len(non_rest_labels)
                phase = frame_idx % cycle
                active_lbl = non_rest_labels[slot] if phase < 14 else REST_LABEL
                vec = synthetic_prototypes[active_lbl]
            else:
                vec = track_res.feature_vector

            pred: SignPrediction = classifier.predict_frame(vec)
            event: DecoderEvent = decoder.update(pred, timestamp_ms=track_res.timestamp_ms)

            if event.committed_token is not None:
                builder.append(event.committed_token)
                committed_tokens.append(event.committed_token)
                speech.speak(event.committed_token)

            total_lat = track_res.inference_latency_ms + pred.inference_latency_ms
            lat_hist.append(total_lat)

            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            fps_hist.append(1.0 / dt if dt > 0 else 0.0)
            if len(fps_hist) > 60:
                fps_hist.pop(0)
                lat_hist.pop(0)

            avg_fps = sum(fps_hist) / len(fps_hist)
            avg_lat = sum(lat_hist) / len(lat_hist)

            if can_display:
                if show_hands or show_face:
                    canvas = tracker.draw_overlays(
                        frame_bgr,
                        track_res,
                        draw_hud=False,
                        draw_kinematics=False,
                        show_face=show_face,
                        show_hands=show_hands,
                    )
                else:
                    canvas = frame_bgr.copy()

                rel_active = track_res.right_face_relation or track_res.left_face_relation
                if not enable_face_tracking:
                    face_status = "Face:OFF"
                elif track_res.face is None:
                    face_status = "Face:WAIT"
                elif rel_active is not None and rel_active.closest_zone != "away":
                    face_status = f"Face:ON ({rel_active.closest_zone.upper()})"
                else:
                    face_status = "Face:ON"

                canvas = render_translator_caption_bar(
                    canvas, event, builder.get_text(), avg_fps, avg_lat, face_status=face_status
                )
                cv2.imshow(window_name, canvas)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (8, 127):
                    builder.backspace()
                elif key == 32:
                    builder.add_space()
                elif key in (ord("c"), ord("C")):
                    builder.clear()
                    decoder.reset()
                elif key in (ord("h"), ord("H")):
                    show_hands = not show_hands
                elif key in (ord("f"), ord("F")):
                    show_face = not show_face
                    print(f"Toggled Face Overlay: {'ON' if show_face else 'OFF'}")
                elif key in (ord("e"), ord("E")) and cam is not None:
                    new_state = cam.set_anti_blur(not cam.anti_blur_mode)
                    print(f"Toggled Anti-Blur: {'ENABLED' if new_state else 'DISABLED'}")
                elif key == ord("[") and cam is not None:
                    print(f"Exposure Decreased: {cam.adjust_exposure(-20)}")
                elif key == ord("]") and cam is not None:
                    print(f"Exposure Increased: {cam.adjust_exposure(+20)}")

            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break
    finally:
        speech.stop()
        if cam is not None:
            cam.stop()
        tracker.close()
        if can_display:
            cv2.destroyAllWindows()

    final_text = builder.get_text()
    print("\n" + "=" * 70)
    print(f"  TRANSLATOR SESSION COMPLETE ({frame_idx} frames)")
    print(f"  Backend:         {tracker.active_backend_name}")
    print(f"  Committed Count: {len(committed_tokens)} ({committed_tokens})")
    print(f"  Transcript:      {final_text!r}")
    if lat_hist:
        print(f"  Avg Latency:     {sum(lat_hist) / len(lat_hist):.2f} ms")
    print("=" * 70)
    return final_text


def main() -> None:
    parser = argparse.ArgumentParser(description="SignVision Real-Time Sign Language Translator")
    parser.add_argument("--model", type=str, default=None, help="Path to trained StaticSignClassifier bundle directory")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device ID (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Frame width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Frame height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Target capture FPS (default: 30)")
    parser.add_argument("--max-hands", type=int, default=2, choices=[1, 2], help="Maximum hands to track (default: 2)")
    parser.add_argument("--no-face", action="store_true", help="Disable facial landmarks and hand-to-face tracking")
    parser.add_argument("--anti-blur", action="store_true", help="Enable manual fast-shutter exposure on Linux")
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "tasks", "solutions", "mediapipe", "rtmpose"],
        help="Preferred tracking backend",
    )
    parser.add_argument(
        "--allow-backend-mismatch",
        action="store_true",
        help="Allow running a model trained on a different tracking backend (warns only)",
    )
    parser.add_argument("--mode", type=str, default="word", choices=["word", "letter"], help="Sentence assembly mode")
    parser.add_argument("--min-confidence", type=float, default=0.72, help="Decoder confidence threshold (default: 0.72)")
    parser.add_argument("--hold-frames", type=int, default=6, help="Consecutive hold frames to commit (default: 6)")
    parser.add_argument("--release-frames", type=int, default=4, help="Rest frames required to re-arm (default: 4)")
    parser.add_argument("--speak", action="store_true", help="Enable non-blocking TTS speech output if available")
    parser.add_argument("--demo-synthetic", action="store_true", help="Run synthetic end-to-end demo without webcam")
    parser.add_argument("--frames", type=int, default=None, help="Stop after N frames")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI window")

    args = parser.parse_args()
    frames = args.frames if args.frames is not None else (90 if args.demo_synthetic else None)

    try:
        run_translator(
            model_dir=args.model,
            camera_id=args.camera,
            width=args.width,
            height=args.height,
            target_fps=args.fps,
            preferred_backend=args.backend,
            allow_backend_mismatch=args.allow_backend_mismatch,
            anti_blur_mode=args.anti_blur,
            max_num_hands=args.max_hands,
            enable_face_tracking=not args.no_face,
            sentence_mode=args.mode,
            min_confidence=args.min_confidence,
            hold_frames=args.hold_frames,
            release_frames=args.release_frames,
            enable_speech=args.speak,
            demo_synthetic=args.demo_synthetic,
            max_frames=frames,
            headless=args.headless,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[TRANSLATOR ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
