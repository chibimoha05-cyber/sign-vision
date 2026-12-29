"""Unified command-line interface for SignVision (`sign-vision`)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import sys
import threading
import time
import webbrowser
from typing import List, Optional

from sign_vision import __version__
from sign_vision.platform_utils import (
    can_open_gui,
    find_macos_arabic_voice,
    find_unicode_font,
    is_apple_silicon,
    is_macos,
    select_onnx_providers,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _cmd_doctor() -> int:
    print("=" * 68)
    print(f"  SignVision v{__version__} Environment Doctor")
    print("=" * 68)
    print(f"OS / Arch:        {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Apple Silicon:    {is_apple_silicon()}")
    print(f"Python:           {sys.version.split()[0]} ({sys.executable})")
    print(f"GUI Capable:      {can_open_gui(False)}")

    for pkg in ("cv2", "mediapipe", "numpy", "sklearn", "onnxruntime", "fastapi", "uvicorn", "arabic_reshaper", "bidi", "torch"):
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]   {pkg:<16} {ver}")
        except ImportError:
            tag = "optional" if pkg in ("torch",) else "missing"
            print(f"  [--]   {pkg:<16} ({tag})")

    print(f"ONNX Providers:   {select_onnx_providers('auto')}")
    print(f"Unicode Font:     {find_unicode_font() or 'NOT FOUND'}")
    if is_macos():
        print(f"macOS AR Voice:   {find_macos_arabic_voice() or 'not installed (say default)'}")
    else:
        print(f"CLI TTS Binary:   {shutil.which('espeak-ng') or shutil.which('espeak') or 'none'}")

    root = _project_root()
    for rel in ("models/hand_landmarker.task", "models/face_landmarker.task", "assets/iraqi_signs"):
        p = root / rel
        state = "present" if p.exists() else "will auto-download on first run"
        print(f"Asset {rel:<28}: {state}")
    print("=" * 68)
    return 0


def _cmd_serve(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(prog="sign-vision serve", description="Launch SignVision Web Studio & Robot API")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (use 0.0.0.0 on robot/LAN)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP/WebSocket port (default: 8000)")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Target camera FPS (default: 30)")
    parser.add_argument("--model", type=str, default=None, help="Optional trained ONNX or joblib model directory")
    parser.add_argument("--delegate", type=str, default="auto", choices=["auto", "gpu", "cpu"])
    parser.add_argument("--no-face", action="store_true", help="Disable face landmark tracking")
    parser.add_argument("--speak", action="store_true", help="Enable server-side TTS (macOS Majed / espeak-ng)")
    parser.add_argument("--lang", type=str, default="ar", choices=["ar", "en", "both"])
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic feed without camera")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    args = parser.parse_args(argv)

    import uvicorn
    from sign_vision.server import SignVisionServiceConfig, create_app

    cfg = SignVisionServiceConfig(
        camera_id=args.camera,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        delegate=args.delegate,
        enable_face_tracking=not args.no_face,
        model_dir=args.model,
        enable_speech=args.speak,
        language=args.lang,
        synthetic=args.synthetic,
    )
    app = create_app(config=cfg)

    open_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{open_host}:{args.port}"
    print(f"[SignVision v{__version__}] Studio UI: {url} | Robot WS: ws://{open_host}:{args.port}/ws/events")

    if not args.no_browser and can_open_gui(False):
        def _open() -> None:
            time.sleep(0.9)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _delegate_example(script_name: str, argv: List[str]) -> int:
    examples_dir = _project_root() / "examples"
    script_path = examples_dir / script_name
    if not script_path.exists():
        print(f"Example script not found: {script_path}", file=sys.stderr)
        return 1

    import importlib.util

    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    if spec is None or spec.loader is None:
        return 1
    mod = importlib.util.module_from_spec(spec)
    old_argv = sys.argv
    sys.argv = [str(script_path)] + argv
    try:
        spec.loader.exec_module(mod)
        mod.main()
        return 0
    finally:
        sys.argv = old_argv


def main(argv: Optional[List[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(
            f"SignVision v{__version__} - Real-Time Sign Language & Robotics Vision CLI\n\n"
            "Commands:\n"
            "  serve        Launch web studio UI + robot WebSocket/MJPEG server (recommended)\n"
            "  live         Launch OpenCV Live Iraqi Sign Card Viewer\n"
            "  capture      Launch Iraqi Sign Dataset Capture Studio (.npz clips)\n"
            "  train-seq    Train & export dynamic ONNX sequence model from .npz clips\n"
            "  train-static Train static single-frame CSV classifier\n"
            "  translate    Launch OpenCV live translator (supports .onnx and .joblib)\n"
            "  demo         Launch raw landmark & kinematics HUD inspector\n"
            "  doctor       Check macOS/Linux/Windows hardware, fonts, voices, and packages\n\n"
            "Run `sign-vision <command> --help` for command options."
        )
        return

    cmd, rest = args[0], args[1:]
    dispatch = {
        "live": "live_signs.py",
        "capture": "capture_signs.py",
        "train-seq": "train_sequence.py",
        "train-static": "train_classifier.py",
        "translate": "translator_app.py",
        "demo": "demo.py",
    }

    if cmd == "doctor":
        raise SystemExit(_cmd_doctor())
    if cmd == "serve":
        raise SystemExit(_cmd_serve(rest))
    if cmd in dispatch:
        raise SystemExit(_delegate_example(dispatch[cmd], rest))

    print(f"Unknown command '{cmd}'. Run `sign-vision --help`.", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
