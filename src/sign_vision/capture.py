"""Camera capture engine providing low-latency, threaded frame acquisition.

Maintains a background thread that continuously drains the hardware buffer so the
consumer always reads the most recent frame without accumulating lag. Supports
cross-platform backend selection and optional adaptive exposure control on Linux.
"""

from __future__ import annotations

import collections
import logging
import platform
import subprocess
import sys
import threading
import time
from typing import Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ThreadedCamera:
    """Background-threaded camera reader returning the latest frame."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        mirror: bool = True,
        backend: Optional[int] = None,
        anti_blur_mode: bool = False,
    ) -> None:
        """Initializes camera parameters without starting the capture thread.

        Args:
            device_index: Camera device ID (default 0).
            width: Desired capture width in pixels.
            height: Desired capture height in pixels.
            target_fps: Desired capture frame rate (default 30).
            mirror: If True, horizontally flips frames for selfie perspective.
            backend: Optional cv2 VideoCapture backend override.
            anti_blur_mode: If True, engages manual fast-shutter tuning on Linux.
        """
        self.device_index = device_index
        self.requested_width = width
        self.requested_height = height
        self.target_fps = target_fps
        self.mirror = mirror
        self.backend = backend

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._is_running = False
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._new_frame_event = threading.Event()

        self._latest_frame: Optional[np.ndarray] = None
        self._frame_index: int = 0
        self._frame_timestamp: float = 0.0

        self._actual_width: int = 0
        self._actual_height: int = 0
        self._actual_fps: float = 0.0

        self._capture_times = collections.deque(maxlen=30)
        self._hardware_fps: float = 0.0

        self.anti_blur_mode: bool = anti_blur_mode
        self.current_exposure_time: int = 150
        self.anti_blur_gain: int = 6
        gamma = 1.45
        inv_gamma = 1.0 / gamma
        self._gamma_lut = np.array(
            [np.clip(((i / 255.0) ** inv_gamma) * 255.0, 0, 255) for i in range(256)],
            dtype=np.uint8,
        )
        self._needs_gamma_boost: bool = False

    @property
    def exposure_val(self) -> int:
        return self.current_exposure_time

    @staticmethod
    def _select_optimal_backend(preferred_backend: Optional[int] = None) -> list[int]:
        """Returns ordered list of backends to attempt based on the current OS."""
        if preferred_backend is not None:
            return [preferred_backend, cv2.CAP_ANY]

        system = platform.system().lower()
        if "linux" in system:
            return [cv2.CAP_V4L2, cv2.CAP_ANY]
        elif "windows" in system:
            return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        elif "darwin" in system:
            return [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
        return [cv2.CAP_ANY]

    def _disable_v4l2_framerate_throttling(self) -> None:
        """Attempts to disable V4L2 dynamic frame-rate throttling on Linux."""
        if "linux" not in platform.system().lower():
            return

        dev_path = f"/dev/video{self.device_index}"
        try:
            subprocess.run(
                ["v4l2-ctl", "-d", dev_path, "-c", "exposure_dynamic_framerate=0"],
                capture_output=True,
                timeout=0.25,
            )
            logger.info("Disabled exposure_dynamic_framerate on %s", dev_path)
        except Exception:
            pass

    def _open_capture_device(self) -> cv2.VideoCapture:
        """Iterates through preferred backends to initialize the video device."""
        backends = self._select_optimal_backend(self.backend)
        last_error = None
        system = platform.system().lower()
        is_mac = "darwin" in system
        fourcc_mjpg = cv2.VideoWriter_fourcc(*"MJPG")

        for b in backends:
            try:
                cap = cv2.VideoCapture(self.device_index, b)
                if cap.isOpened():
                    # Strict V4L2/DirectShow order; AVFoundation manages its own native pixel format (NV12/BGRA)
                    if not is_mac:
                        try:
                            cap.set(cv2.CAP_PROP_FOURCC, fourcc_mjpg)
                        except Exception:
                            pass

                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
                    cap.set(cv2.CAP_PROP_FPS, self.target_fps)

                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass

                    if "linux" in system:
                        try:
                            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                        except Exception:
                            pass

                    self._actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.requested_width)
                    self._actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.requested_height)
                    self._actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or self.target_fps)

                    logger.info(
                        "Opened camera %d with backend %s (%dx%d @ %.1f FPS)",
                        self.device_index,
                        b,
                        self._actual_width,
                        self._actual_height,
                        self._actual_fps,
                    )
                    if not is_mac or self.anti_blur_mode:
                        self._apply_v4l2_exposure_settings()
                    return cap
                cap.release()
            except Exception as e:
                last_error = e

        mac_hint = (
            " On macOS, ensure Camera permission is granted in "
            "System Settings -> Privacy & Security -> Camera for your terminal/IDE."
            if is_mac
            else ""
        )
        raise RuntimeError(
            f"Failed to open camera device {self.device_index} across backends {backends}. "
            f"Last error: {last_error}.{mac_hint}"
        )

    def start(self) -> ThreadedCamera:
        """Opens camera and starts the background acquisition thread."""
        if self._is_running:
            return self

        self._cap = self._open_capture_device()
        self._is_running = True
        self._new_frame_event.clear()
        self._capture_times.clear()

        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"CameraReader-{self.device_index}",
            daemon=True,
        )
        self._thread.start()
        return self

    def _capture_loop(self) -> None:
        """Continuous background thread discarding buffered frames and storing newest."""
        while self._is_running and self._cap is not None:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.002)
                continue

            now = time.perf_counter()

            self._capture_times.append(now)
            if len(self._capture_times) >= 2:
                duration = self._capture_times[-1] - self._capture_times[0]
                if duration > 0:
                    self._hardware_fps = (len(self._capture_times) - 1) / duration

            with self._condition:
                self._latest_frame = frame
                self._frame_index += 1
                self._frame_timestamp = time.monotonic()
                self._new_frame_event.set()
                self._condition.notify_all()

    def _checkout_latest_locked(self) -> Tuple[np.ndarray, int, float]:
        """Returns an owned frame (flipped lazily on demand) while holding `_lock`."""
        assert self._latest_frame is not None
        raw = self._latest_frame
        idx = self._frame_index
        ts = self._frame_timestamp
        frame = cv2.flip(raw, 1) if self.mirror else raw.copy()
        return frame, idx, ts

    def read_new_frame(
        self, last_consumed_index: int = -1, timeout: float = 0.1
    ) -> Tuple[bool, Optional[np.ndarray], int, float]:
        """Waits for and returns a strictly new unique hardware camera frame.

        Guarantees that each camera frame is processed exactly once by tracking the
        hardware frame index, completely eliminating duplicate frame processing.

        Args:
            last_consumed_index: The index of the previously processed frame.
            timeout: Maximum wait time in seconds.

        Returns:
            Tuple of (success, frame_bgr, frame_index, timestamp_seconds).
        """
        if not self._is_running:
            return False, None, last_consumed_index, 0.0

        with self._condition:
            if self._latest_frame is None or self._frame_index <= last_consumed_index:
                has_new = self._condition.wait_for(
                    lambda: (self._latest_frame is not None and self._frame_index > last_consumed_index)
                    or not self._is_running,
                    timeout=timeout,
                )
                if not has_new or not self._is_running:
                    return False, None, last_consumed_index, 0.0

            if self._latest_frame is None:
                return False, None, last_consumed_index, 0.0

            frame, idx, ts = self._checkout_latest_locked()

        if self.anti_blur_mode and self._gamma_lut is not None:
            if idx % 15 == 0:
                mean_lum = float(np.mean(frame))
                self._needs_gamma_boost = mean_lum < 85.0

            if getattr(self, "_needs_gamma_boost", False):
                frame = cv2.LUT(frame, self._gamma_lut)
        else:
            self._needs_gamma_boost = False

        return True, frame, idx, ts

    def set_anti_blur(self, enabled: bool, exposure_time: Optional[int] = None) -> bool:
        """Toggles fast-shutter mode to eliminate motion blur on Linux."""
        self.anti_blur_mode = enabled
        if exposure_time is not None:
            self.current_exposure_time = int(np.clip(exposure_time, 20, 600))
        return self._apply_v4l2_exposure_settings()

    def adjust_exposure(self, delta: int) -> int:
        """Increases or decreases manual exposure time by delta."""
        self.current_exposure_time = int(np.clip(self.current_exposure_time + delta, 20, 600))
        self.anti_blur_mode = True
        self._apply_v4l2_exposure_settings()
        return self.current_exposure_time

    def _apply_v4l2_exposure_settings(self) -> bool:
        """Executes hardware exposure controls on Linux (V4L2) with OpenCV fallback on Windows/macOS."""
        system = platform.system().lower()
        if "linux" not in system:
            return self._apply_opencv_exposure_settings()

        dev_path = f"/dev/video{self.device_index}"
        try:
            if self.anti_blur_mode:
                subprocess.run(["v4l2-ctl", "-d", dev_path, "-c", "auto_exposure=1"], capture_output=True, timeout=0.25)
                subprocess.run(
                    ["v4l2-ctl", "-d", dev_path, "-c", "exposure_dynamic_framerate=0"],
                    capture_output=True,
                    timeout=0.25,
                )
                subprocess.run(
                    ["v4l2-ctl", "-d", dev_path, "-c", f"exposure_time_absolute={self.current_exposure_time}"],
                    capture_output=True,
                    timeout=0.25,
                )
                subprocess.run(
                    ["v4l2-ctl", "-d", dev_path, "-c", f"gain={self.anti_blur_gain}"],
                    capture_output=True,
                    timeout=0.25,
                )
                logger.info(
                    "V4L2 fast shutter enabled on %s (exposure=%d, gain=%d)",
                    dev_path,
                    self.current_exposure_time,
                    self.anti_blur_gain,
                )
            else:
                subprocess.run(["v4l2-ctl", "-d", dev_path, "-c", "auto_exposure=3"], capture_output=True, timeout=0.25)
                dyn_fps = "0" if self.target_fps >= 25 else "1"
                subprocess.run(
                    ["v4l2-ctl", "-d", dev_path, "-c", f"exposure_dynamic_framerate={dyn_fps}"],
                    capture_output=True,
                    timeout=0.25,
                )
                logger.info("V4L2 auto-exposure enabled on %s (dynamic_framerate=%s)", dev_path, dyn_fps)
            return True
        except Exception as e:
            logger.debug("Could not configure V4L2 exposure on %s: %s", dev_path, e)
            return self._apply_opencv_exposure_settings()

    def _apply_opencv_exposure_settings(self) -> bool:
        """Cross-platform OpenCV VideoCapture exposure fallback for Windows (DSHOW/MSMF).

        macOS AVFoundation manages auto-exposure at the OS driver level and rejects
        DirectShow/V4L2 exposure constants, so manual shutter writes are skipped there.
        """
        if "darwin" in platform.system().lower():
            logger.debug("Skipping manual OpenCV exposure write on macOS AVFoundation.")
            return False
        if self._cap is None or not self._cap.isOpened():
            return False
        try:
            if self.anti_blur_mode:
                # Disable auto-exposure (0.25 on DirectShow / 1 on some backends)
                self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                # Map exposure_time [20..600] -> typical DSHOW log2 scale [-8..-2]
                norm = float(np.clip((self.current_exposure_time - 20.0) / 580.0, 0.0, 1.0))
                dshow_exp = -8.0 + norm * 6.0
                self._cap.set(cv2.CAP_PROP_EXPOSURE, dshow_exp)
                logger.info("OpenCV manual exposure applied (val=%.2f)", dshow_exp)
            else:
                self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
                logger.info("OpenCV auto-exposure restored")
            return True
        except Exception as e:
            logger.debug("Could not configure OpenCV exposure: %s", e)
            return False

    def adjust_brightness(self, delta: float) -> Optional[float]:
        """Adjusts camera hardware brightness via OpenCV when supported by the driver."""
        if self._cap is None or not self._cap.isOpened():
            return None
        try:
            cur = float(self._cap.get(cv2.CAP_PROP_BRIGHTNESS))
            new_val = float(np.clip(cur + delta, -64.0, 255.0))
            self._cap.set(cv2.CAP_PROP_BRIGHTNESS, new_val)
            return float(self._cap.get(cv2.CAP_PROP_BRIGHTNESS))
        except Exception:
            return None

    def _restore_v4l2_auto_exposure(self) -> None:
        """Restores hardware auto-exposure on exit so the camera is not left dark."""
        system = platform.system().lower()
        if "darwin" in system:
            return
        if "linux" not in system:
            if self._cap is not None and self._cap.isOpened():
                try:
                    self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
                except Exception:
                    pass
            return

        dev_path = f"/dev/video{self.device_index}"
        try:
            subprocess.run(["v4l2-ctl", "-d", dev_path, "-c", "auto_exposure=3"], capture_output=True, timeout=0.25)
            subprocess.run(
                ["v4l2-ctl", "-d", dev_path, "-c", "exposure_dynamic_framerate=1"],
                capture_output=True,
                timeout=0.25,
            )
        except Exception:
            pass

    def read(self, timeout: float = 1.0) -> Tuple[bool, Optional[np.ndarray]]:
        """Reads the newest captured frame. Compatible with the cv2.VideoCapture interface.

        Args:
            timeout: Maximum wait time for a frame in seconds.

        Returns:
            (success, frame_bgr)
        """
        success, frame, _, _ = self.read_latest(timeout=timeout)
        return success, frame

    def read_latest(
        self, timeout: float = 1.0
    ) -> Tuple[bool, Optional[np.ndarray], int, float]:
        """Reads the latest frame along with its monotonic index and capture timestamp.

        Args:
            timeout: Seconds to wait for at least one frame.

        Returns:
            Tuple of (success, frame_bgr, frame_index, timestamp_seconds).
        """
        if not self._is_running:
            return False, None, 0, 0.0

        if not self._new_frame_event.wait(timeout=timeout):
            return False, None, 0, 0.0

        with self._lock:
            if self._latest_frame is None:
                return False, None, 0, 0.0
            frame, idx, ts = self._checkout_latest_locked()

        return True, frame, idx, ts

    def stop(self) -> None:
        """Stops the capture thread and releases video device resources."""
        with self._condition:
            self._is_running = False
            self._new_frame_event.set()
            self._condition.notify_all()

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
            self._thread = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        self._restore_v4l2_auto_exposure()

        with self._lock:
            self._latest_frame = None

    def release(self) -> None:
        """Alias for stop() matching OpenCV conventions."""
        self.stop()

    def close(self) -> None:
        """Alias for stop()."""
        self.stop()

    def is_opened(self) -> bool:
        """Returns True if the camera device is currently open and running."""
        return self._is_running and (self._cap is not None and self._cap.isOpened())

    @property
    def actual_size(self) -> Tuple[int, int]:
        """Returns (width, height) of the active camera capture stream."""
        return (self._actual_width, self._actual_height)

    @property
    def actual_fps(self) -> float:
        """Returns the configured FPS of the camera stream."""
        return self._actual_fps

    @property
    def hardware_fps(self) -> float:
        """Returns the real-time empirical hardware capture FPS."""
        return self._hardware_fps

    @property
    def camera_fps(self) -> float:
        """Alias for hardware_fps."""
        return self._hardware_fps

    def __enter__(self) -> ThreadedCamera:
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
