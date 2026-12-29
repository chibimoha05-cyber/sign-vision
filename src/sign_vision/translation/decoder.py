"""Temporal sign decoding, anti-repeat hysteresis, sentence assembly, and TTS hook.

Converts noisy frame-level classifier streams into stable discrete tokens,
maintains UTF-8 (Arabic & English) word or character transcripts, and exposes
a non-blocking audio speech callback interface.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import queue
import shutil
import subprocess
import threading
import time
from typing import Callable, Deque, Dict, List, Literal, Optional, Tuple

from sign_vision.platform_utils import find_macos_arabic_voice, has_arabic
from sign_vision.translation.classifier import SignPrediction
from sign_vision.translation.dataset import REST_LABEL

logger = logging.getLogger(__name__)

DecoderState = Literal["IDLE", "HOLDING", "COMMITTED", "COOLDOWN"]


@dataclass(slots=True)
class DecoderEvent:
    """Frame-level output produced by `TemporalSignDecoder`."""

    committed_token: Optional[str]
    candidate_label: Optional[str]
    candidate_confidence: float
    candidate_progress: float
    state: DecoderState


class TemporalSignDecoder:
    """Stabilizes per-frame sign predictions with probability smoothing and anti-repeat gates."""

    def __init__(
        self,
        window_size: int = 7,
        min_confidence: float = 0.72,
        min_hold_frames: int = 6,
        release_frames: int = 4,
        repeat_cooldown_ms: Optional[float] = None,
        rest_label: str = REST_LABEL,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if min_hold_frames < 1:
            raise ValueError(f"min_hold_frames must be >= 1, got {min_hold_frames}")
        if release_frames < 1:
            raise ValueError(f"release_frames must be >= 1, got {release_frames}")

        self.window_size = int(window_size)
        self.min_confidence = float(min_confidence)
        self.min_hold_frames = int(min_hold_frames)
        self.release_frames = int(release_frames)
        self.repeat_cooldown_ms = float(repeat_cooldown_ms) if repeat_cooldown_ms is not None else None
        self.rest_label = str(rest_label)

        self._window: Deque[Dict[str, float]] = deque(maxlen=self.window_size)
        self._current_candidate: Optional[str] = None
        self._hold_count: int = 0
        self._rest_streak: int = 0
        self._armed: bool = True
        self._last_committed_label: Optional[str] = None
        self._last_commit_time_ms: Optional[float] = None
        self._state: DecoderState = "IDLE"

    def reset(self) -> None:
        """Resets rolling buffers and re-arms the decoder."""
        self._window.clear()
        self._current_candidate = None
        self._hold_count = 0
        self._rest_streak = 0
        self._armed = True
        self._last_committed_label = None
        self._last_commit_time_ms = None
        self._state = "IDLE"

    def _smoothed_top(self) -> Tuple[Optional[str], float]:
        """Computes the top label and average probability across the rolling window."""
        if not self._window:
            return None, 0.0

        totals: Dict[str, float] = {}
        for dist in self._window:
            for lbl, prob in dist.items():
                totals[lbl] = totals.get(lbl, 0.0) + prob

        denom = float(len(self._window))
        best_label = max(totals, key=lambda k: totals[k])
        return best_label, totals[best_label] / denom

    def update(
        self,
        prediction: SignPrediction,
        timestamp_ms: Optional[float] = None,
    ) -> DecoderEvent:
        """Processes one frame prediction and returns the resulting decoder event."""
        now_ms = float(timestamp_ms) if timestamp_ms is not None else time.perf_counter() * 1000.0
        is_rest_frame = bool(prediction.is_rest or prediction.label == self.rest_label)

        if is_rest_frame:
            self._window.append({self.rest_label: 1.0})
            self._hold_count = 0
            self._current_candidate = None
            self._rest_streak += 1

            if not self._armed and self._rest_streak >= self.release_frames:
                self._armed = True
                self._last_committed_label = None
                self._window.clear()
                self._state = "IDLE"
            elif self._armed:
                self._state = "IDLE"
            else:
                self._state = "COOLDOWN"

            return DecoderEvent(
                committed_token=None,
                candidate_label=None,
                candidate_confidence=0.0,
                candidate_progress=0.0,
                state=self._state,
            )

        self._rest_streak = 0
        if prediction.top_k:
            dist = {str(lbl): float(prob) for lbl, prob in prediction.top_k}
        else:
            dist = {str(prediction.label): float(prediction.confidence)}
        self._window.append(dist)

        top_label, top_conf = self._smoothed_top()

        if top_label is None or top_label == self.rest_label or top_conf < self.min_confidence:
            self._hold_count = 0
            self._current_candidate = None
            self._state = "IDLE" if self._armed else "COOLDOWN"
            return DecoderEvent(
                committed_token=None,
                candidate_label=None if top_label == self.rest_label else top_label,
                candidate_confidence=float(top_conf),
                candidate_progress=0.0,
                state=self._state,
            )

        if not self._armed and top_label == self._last_committed_label:
            if (
                self.repeat_cooldown_ms is not None
                and self._last_commit_time_ms is not None
                and (now_ms - self._last_commit_time_ms) >= self.repeat_cooldown_ms
            ):
                self._armed = True
                self._hold_count = 0
            else:
                self._state = "COOLDOWN"
                return DecoderEvent(
                    committed_token=None,
                    candidate_label=top_label,
                    candidate_confidence=float(top_conf),
                    candidate_progress=1.0,
                    state="COOLDOWN",
                )

        if not self._armed and top_label != self._last_committed_label:
            self._armed = True
            self._hold_count = 0

        if top_label == self._current_candidate:
            self._hold_count += 1
        else:
            self._current_candidate = top_label
            self._hold_count = 1

        progress = min(1.0, self._hold_count / float(self.min_hold_frames))

        if self._hold_count >= self.min_hold_frames:
            self._armed = False
            self._last_committed_label = top_label
            self._last_commit_time_ms = now_ms
            self._hold_count = 0
            self._state = "COMMITTED"
            return DecoderEvent(
                committed_token=top_label,
                candidate_label=top_label,
                candidate_confidence=float(top_conf),
                candidate_progress=1.0,
                state="COMMITTED",
            )

        self._state = "HOLDING"
        return DecoderEvent(
            committed_token=None,
            candidate_label=top_label,
            candidate_confidence=float(top_conf),
            candidate_progress=progress,
            state="HOLDING",
        )


class SentenceBuilder:
    """UTF-8 token accumulator supporting word-level and letter-spelling modes."""

    SPACE_TOKENS = {"SPACE", "_SPACE_"}
    BACKSPACE_TOKENS = {"BACKSPACE", "DELETE", "_BACKSPACE_"}
    CLEAR_TOKENS = {"CLEAR", "_CLEAR_"}

    def __init__(self, mode: Literal["word", "letter"] = "word") -> None:
        if mode not in ("word", "letter"):
            raise ValueError(f"mode must be 'word' or 'letter', got '{mode}'")
        self.mode: Literal["word", "letter"] = mode
        self._tokens: List[str] = []

    @property
    def tokens(self) -> List[str]:
        return list(self._tokens)

    def append(self, token: str) -> str:
        """Appends a committed sign token or executes a reserved control token."""
        if not token:
            return self.get_text()

        upper = token.strip().upper()
        if upper in self.SPACE_TOKENS:
            return self.add_space()
        if upper in self.BACKSPACE_TOKENS:
            self.backspace()
            return self.get_text()
        if upper in self.CLEAR_TOKENS:
            self.clear()
            return self.get_text()

        self._tokens.append(token)
        return self.get_text()

    def add_space(self) -> str:
        """Inserts a space separator in letter mode (or preserves word separation)."""
        if self.mode == "letter":
            if self._tokens and self._tokens[-1] != " ":
                self._tokens.append(" ")
        return self.get_text()

    def backspace(self) -> Optional[str]:
        """Removes and returns the most recently appended token, if any."""
        if not self._tokens:
            return None
        return self._tokens.pop()

    def clear(self) -> None:
        """Clears the entire accumulated transcript."""
        self._tokens.clear()

    def get_text(self) -> str:
        """Returns the current assembled UTF-8 text."""
        if self.mode == "letter":
            return "".join(self._tokens)
        return " ".join(self._tokens)


class SpeechHook:
    """Non-blocking background TTS worker that fails gracefully when no engine exists."""

    def __init__(
        self,
        speaker_fn: Optional[Callable[[str], None]] = None,
        enabled: bool = True,
        max_queue_size: int = 16,
    ) -> None:
        self.enabled = bool(enabled)
        self._custom_speaker = speaker_fn
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=max_queue_size)
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._backend_name, self._resolved_fn = self._discover_backend()

    def _discover_backend(self) -> Tuple[str, Optional[Callable[[str], None]]]:
        if self._custom_speaker is not None:
            return "custom", self._custom_speaker

        try:
            import pyttsx3  # type: ignore

            def _speak_pyttsx3(text: str) -> None:
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()

            return "pyttsx3", _speak_pyttsx3
        except Exception:
            pass

        for binary in ("say", "espeak-ng", "espeak"):
            found = shutil.which(binary)
            if found:
                if binary == "say":
                    ar_voice = find_macos_arabic_voice()

                    def _speak_say(text: str, exe: str = found, arabic_voice: Optional[str] = ar_voice) -> None:
                        cmd = [exe, "-v", arabic_voice, text] if (arabic_voice and has_arabic(text)) else [exe, text]
                        subprocess.run(cmd, capture_output=True, check=False, timeout=10)

                    return binary, _speak_say

                def _speak_cli(text: str, exe: str = found) -> None:
                    cmd = [exe, "-v", "ar", text] if has_arabic(text) else [exe, text]
                    subprocess.run(cmd, capture_output=True, check=False, timeout=10)

                return binary, _speak_cli

        return "none", None

    @property
    def is_available(self) -> bool:
        return self._resolved_fn is not None

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def start(self) -> None:
        """Starts the background speech worker thread if a backend is available."""
        if not self.enabled or not self.is_available or self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker, name="SignVisionSpeechWorker", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while self._running:
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                break
            if self._resolved_fn is not None:
                try:
                    self._resolved_fn(text)
                except Exception as exc:
                    logger.debug("SpeechHook playback failed: %s", exc)

    def speak(self, text: str) -> bool:
        """Enqueues text for asynchronous speech playback without blocking the caller."""
        if not self.enabled or not self.is_available or not text.strip():
            return False
        if not self._running:
            self.start()
        try:
            self._queue.put_nowait(text.strip())
            return True
        except queue.Full:
            return False

    def stop(self) -> None:
        """Stops the background speech worker cleanly."""
        self._running = False
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def __enter__(self) -> SpeechHook:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()
