"""Shared asynchronous tracking worker for decoupling inference from UI/streaming loops."""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple
import numpy as np

from sign_vision.engine import SignHandTracker
from sign_vision.schema import FrameTrackingResult


class AsyncTrackerWorker:
    """Single-slot latest-frame background inference worker.

    Drops stale intermediate frames rather than queueing latency, and stamps each
    completed result with a monotonic sequence ID so downstream spotters, decoders,
    and robot event consumers process each tracked result at most once.
    """

    def __init__(self, tracker: SignHandTracker, name: str = "SignVisionAsyncTracker") -> None:
        self._tracker = tracker
        self._thread_name = name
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

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> AsyncTrackerWorker:
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=self._thread_name, daemon=True)
        self._thread.start()
        return self

    def submit(self, frame_bgr: np.ndarray, timestamp_ms: float, *, copy: bool = True) -> int:
        """Submits the newest camera frame; overwrites any unstarted pending frame."""
        payload = frame_bgr.copy() if copy else frame_bgr
        with self._cond:
            self._pending_frame = payload
            self._pending_ts_ms = float(timestamp_ms)
            self._pending_seq += 1
            seq = self._pending_seq
            self._cond.notify()
        return seq

    def get_latest(self) -> Tuple[Optional[FrameTrackingResult], int, float]:
        """Returns `(latest_result, result_seq, inference_fps)`."""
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

    def __enter__(self) -> AsyncTrackerWorker:
        return self.start()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()
