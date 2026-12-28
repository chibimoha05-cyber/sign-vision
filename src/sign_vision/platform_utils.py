"""Cross-platform helpers for macOS, Linux, Windows, Arabic RTL text, and ONNX providers."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from typing import List, Optional

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")

_FONT_CANDIDATES_BY_PLATFORM = {
    "darwin": (
        "/System/Library/Fonts/SFArabic.ttf",
        "/System/Library/Fonts/GeezaPro.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ),
    "win32": (
        "C:/Windows/Fonts/tahoma.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ),
    "linux": (
        "/usr/share/fonts/noto/NotoSansArabic-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ),
}

_ARABIC_MAC_VOICES = ("Majed", "Mariam", "Tarik", "Laila", "Maged")
_CACHED_MAC_ARABIC_VOICE: Optional[str] = None
_MAC_ARABIC_VOICE_CHECKED: bool = False


def is_macos() -> bool:
    """Returns True when running on macOS (Darwin)."""
    return sys.platform == "darwin"


def is_apple_silicon() -> bool:
    """Returns True when running on Apple Silicon (arm64 macOS)."""
    return is_macos() and platform.machine().lower() in ("arm64", "aarch64")


def can_open_gui(headless: bool = False) -> bool:
    """Returns True when the current platform and session can open a native GUI window."""
    if headless:
        return False
    if sys.platform in ("darwin", "win32"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def has_arabic(text: str) -> bool:
    """Returns True if `text` contains any Arabic Unicode characters."""
    return bool(text and _ARABIC_RE.search(text))


def shape_rtl_text(text: str) -> str:
    """Shapes Arabic ligatures and applies BiDi reordering for non-HarfBuzz renderers (Pillow)."""
    if not has_arabic(text):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        reshaped = arabic_reshaper.reshape(text)
        return str(get_display(reshaped))
    except Exception:
        return text


def find_unicode_font() -> Optional[str]:
    """Finds the best locally installed Unicode / Arabic-capable font for the active OS."""
    key = "darwin" if sys.platform == "darwin" else ("win32" if sys.platform == "win32" else "linux")
    ordered_groups = [key] + [k for k in ("darwin", "linux", "win32") if k != key]
    for group in ordered_groups:
        for candidate in _FONT_CANDIDATES_BY_PLATFORM[group]:
            if os.path.exists(candidate):
                return candidate
    return None


def find_macos_arabic_voice() -> Optional[str]:
    """Discovers an installed macOS `say` Arabic voice (e.g., Majed)."""
    global _CACHED_MAC_ARABIC_VOICE, _MAC_ARABIC_VOICE_CHECKED
    if _MAC_ARABIC_VOICE_CHECKED:
        return _CACHED_MAC_ARABIC_VOICE
    _MAC_ARABIC_VOICE_CHECKED = True

    if not is_macos() or shutil.which("say") is None:
        return None
    try:
        proc = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=2.0, check=False)
        lines = proc.stdout.splitlines()
    except Exception:
        return None

    available: dict[str, str] = {}
    for line in lines:
        parts = line.split()
        if len(parts) >= 2:
            voice_name = parts[0]
            locale = parts[1]
            available[voice_name] = locale

    for preferred in _ARABIC_MAC_VOICES:
        if preferred in available:
            _CACHED_MAC_ARABIC_VOICE = preferred
            return preferred

    for voice_name, locale in available.items():
        if locale.lower().startswith("ar"):
            _CACHED_MAC_ARABIC_VOICE = voice_name
            return voice_name
    return None


def select_onnx_providers(preferred: str = "auto") -> List[str]:
    """Returns ordered ONNXRuntime ExecutionProviders for the current hardware."""
    try:
        import onnxruntime as ort

        avail = list(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    pref = preferred.lower()
    if pref == "cpu":
        return ["CPUExecutionProvider"]
    if pref == "coreml" and "CoreMLExecutionProvider" in avail:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    if pref == "cuda" and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    # Auto: prefer CUDA on NVIDIA/Jetson; on macOS keep CPU first for tiny (<1MB) temporal
    # models unless CoreML is explicitly requested, avoiding CoreML graph-compile startup latency.
    ordered: List[str] = []
    if "CUDAExecutionProvider" in avail:
        ordered.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in avail:
        ordered.append("CPUExecutionProvider")
    return ordered or avail[:1] or ["CPUExecutionProvider"]
