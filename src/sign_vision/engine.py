"""Real-time biomechanical hand tracking engine.

Provides multi-backend hand detection and tracking with temporal stabilization,
dual-mode recovery, inter-hand non-maximum suppression, and persistent left/right
identity association.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional, Tuple
import urllib.request
import cv2
import numpy as np

from dataclasses import dataclass
from sign_vision.schema import (
    LANDMARK_COUNT,
    SCHEMA_VERSION,
    TOTAL_FEATURE_DIM,
    FEATURE_DIM_V1,
    FEATURE_DIM_V2,
    FEATURE_DIM_V3,
    FEATURE_DIM_V4,
    FaceContextData,
    FrameTrackingResult,
    HandFaceRelation,
    SingleHandData,
    build_feature_vector,
)
from sign_vision.face import (
    FACE_KEY_LOCAL_INDICES,
    FACE_WIREFRAME_CONNECTIONS,
    FaceContextTracker,
    compute_hand_face_relation,
)
from sign_vision.kinematics import (
    FINGER_NAMES,
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_TIP,
    RING_MCP,
    RING_TIP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    HandKinematicsEngine,
    KinematicFeatures,
)
from sign_vision.gestures import HandGestureStateMachine
from sign_vision.transforms import (
    HandStabilizer,
    OneEuroFilter,
    compute_bounding_box,
    normalize_landmarks,
)
from sign_vision.backends import RTMPoseBackend

logger = logging.getLogger(__name__)

HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

_HAND_POLYLINE_CHAINS: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (5, 9, 10, 11, 12),
    (9, 13, 14, 15, 16),
    (13, 17, 18, 19, 20),
    (0, 17),
)

_FACE_POLYLINE_CHAINS: Tuple[Tuple[int, ...], ...] = (
    (3, 1, 0, 2, 4),
    (6, 7, 8),
    (9, 10, 11),
    (12, 13),
    (14, 15),
    (5, 16, 17),
    (18, 17, 19),
    (22, 20, 23, 21, 22),
    (29, 27, 25, 24, 26, 28, 30),
)


def _fill_translucent_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color_bgr: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Blend a translucent rectangle onto its ROI slice in place."""
    h, w = img.shape[:2]
    rx1, ry1 = max(0, int(x1)), max(0, int(y1))
    rx2, ry2 = min(w, int(x2)), min(h, int(y2))
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = img[ry1:ry2, rx1:rx2]
    inv = 1.0 - float(alpha)
    a = float(alpha)
    cv2.convertScaleAbs(roi, dst=roi, alpha=inv, beta=0.0)
    if color_bgr != (0, 0, 0):
        add_bgr = np.array(
            [int(round(color_bgr[0] * a)), int(round(color_bgr[1] * a)), int(round(color_bgr[2] * a))],
            dtype=np.uint8,
        )
        cv2.add(roi, add_bgr, dst=roi)


def ensure_model_asset(target_path: str = "models/hand_landmarker.task") -> Optional[str]:
    """Ensures that the official MediaPipe hand_landmarker.task model is present."""
    model_file = Path(target_path).resolve()
    if model_file.exists() and model_file.stat().st_size > 1_000_000:
        return str(model_file)

    model_file.parent.mkdir(parents=True, exist_ok=True)
    temp_target = model_file.with_suffix(".download.tmp")

    logger.info("Downloading official MediaPipe HandLandmarker model to %s...", model_file)
    try:
        urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, str(temp_target))
        if temp_target.stat().st_size > 1_000_000:
            temp_target.replace(model_file)
            logger.info("Successfully downloaded and verified %s (size: %d bytes)", model_file, model_file.stat().st_size)
            return str(model_file)
        if temp_target.exists():
            temp_target.unlink()
    except Exception as e:
        logger.warning("Could not download model asset: %s. Will attempt Solutions backend.", e)
        if temp_target.exists():
            temp_target.unlink()

    return None


@dataclass
class SignHandTrackerOptions:
    """Configuration options for SignHandTracker."""

    model_path: Optional[str] = "models/hand_landmarker.task"
    max_num_hands: int = 2
    min_detection_confidence: float = 0.40
    min_presence_confidence: float = 0.35
    min_tracking_confidence: float = 0.35
    enable_smoothing: bool = True
    smoothing_mode: Literal["one_euro", "fast", "unfiltered"] = "one_euro"
    inference_width: Optional[int] = 480
    enhance_lighting: bool = False
    lighting_mode: Literal["auto_gamma", "clahe_y", "linear"] = "auto_gamma"
    sharpen_finger_edges: bool = False
    static_image_mode_on_drift: bool = True
    enable_image_fallback: bool = True
    image_fallback_cooldown_frames: int = 5
    max_coast_frames: int = 1
    enforce_bone_rigidity: bool = False
    preferred_backend: Literal["auto", "tasks", "solutions", "mediapipe", "rtmpose"] = "auto"
    delegate: Literal["auto", "gpu", "cpu"] = "auto"
    cpu_num_threads: Optional[int] = None
    alpha_slow: float = 0.45
    alpha_fast: float = 0.85
    enable_face_tracking: bool = True
    face_model_path: Optional[str] = "models/face_landmarker.task"
    face_inference_width: int = 256
    face_cadence: int = 1
    parallel_face_inference: bool = True
    non_blocking_face: bool = False


class _HandTrackState:
    """Internal spatial identity tracker and temporal coasting buffer per hand."""

    def __init__(self, handedness: Literal["Left", "Right"]) -> None:
        self.handedness: Literal["Left", "Right"] = handedness
        self.is_locked: bool = False
        self.coast_count: int = 0
        self.last_wrist_norm: np.ndarray = np.array([0.5, 0.5], dtype=np.float32)
        self.last_palm_center: np.ndarray = np.array([0.5, 0.5], dtype=np.float32)
        self.last_raw_smoothed: Optional[np.ndarray] = None
        self.last_world_smoothed: Optional[np.ndarray] = None
        self.last_confidence: float = 0.0
        self.last_timestamp_sec: float = 0.0
        self.wrist_velocity: float = 0.0
        self.palm_velocity_vec: np.ndarray = np.zeros(2, dtype=np.float32)
        self.joint_velocities: Optional[np.ndarray] = None
        self.last_palm_orientation: Optional[np.ndarray] = None
        self.consecutive_flip_count: int = 0
        self.last_curls: Optional[np.ndarray] = None
        self.last_splays: Optional[np.ndarray] = None
        self.last_pinches: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.is_locked = False
        self.coast_count = 0
        self.last_raw_smoothed = None
        self.last_world_smoothed = None
        self.last_confidence = 0.0
        self.wrist_velocity = 0.0
        self.palm_velocity_vec = np.zeros(2, dtype=np.float32)
        self.joint_velocities = None
        self.last_palm_orientation = None
        self.consecutive_flip_count = 0
        self.last_curls = None
        self.last_splays = None
        self.last_pinches = None


class SignHandTracker:
    """Real-time hand and face landmark tracking engine."""

    def __init__(
        self,
        model_path: Optional[str] = "models/hand_landmarker.task",
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.40,
        min_presence_confidence: float = 0.35,
        min_tracking_confidence: float = 0.35,
        enable_smoothing: bool = True,
        smoothing_mode: Literal["one_euro", "fast", "unfiltered"] = "one_euro",
        inference_width: Optional[int] = 480,
        enhance_lighting: bool = False,
        lighting_mode: Literal["auto_gamma", "clahe_y", "linear"] = "auto_gamma",
        sharpen_finger_edges: bool = False,
        static_image_mode_on_drift: bool = True,
        enable_image_fallback: bool = True,
        image_fallback_cooldown_frames: int = 5,
        max_coast_frames: int = 1,
        enforce_bone_rigidity: bool = False,
        preferred_backend: Literal["auto", "tasks", "solutions", "mediapipe", "rtmpose"] = "auto",
        delegate: Literal["auto", "gpu", "cpu"] = "auto",
        cpu_num_threads: Optional[int] = None,
        alpha_slow: float = 0.45,
        alpha_fast: float = 0.85,
        enable_face_tracking: bool = True,
        face_model_path: Optional[str] = "models/face_landmarker.task",
        face_inference_width: int = 256,
        face_cadence: int = 1,
        parallel_face_inference: bool = True,
        non_blocking_face: bool = False,
        options: Optional[SignHandTrackerOptions] = None,
    ) -> None:
        """Initializes the hand & face tracking engine and underlying inference backends."""
        if options is not None:
            self.model_path = options.model_path
            self.max_num_hands = options.max_num_hands
            self.min_detection_confidence = options.min_detection_confidence
            self.min_presence_confidence = options.min_presence_confidence
            self.min_tracking_confidence = options.min_tracking_confidence
            self.enable_smoothing = options.enable_smoothing
            smoothing_mode = options.smoothing_mode
            self.inference_width = options.inference_width
            self.enhance_lighting = options.enhance_lighting
            self.lighting_mode: Literal["auto_gamma", "clahe_y", "linear"] = options.lighting_mode
            self.sharpen_finger_edges = options.sharpen_finger_edges
            self.static_image_mode_on_drift = options.static_image_mode_on_drift
            self.enable_image_fallback = options.enable_image_fallback
            self.image_fallback_cooldown_frames = max(0, int(options.image_fallback_cooldown_frames))
            self.max_coast_frames = int(options.max_coast_frames)
            self.enforce_bone_rigidity = options.enforce_bone_rigidity
            preferred_backend = options.preferred_backend
            self.delegate: Literal["auto", "gpu", "cpu"] = options.delegate
            cpu_threads_opt = options.cpu_num_threads
            alpha_slow = options.alpha_slow
            alpha_fast = options.alpha_fast
            self.enable_face_tracking = bool(options.enable_face_tracking)
            self.face_model_path = options.face_model_path
            self.face_inference_width = int(options.face_inference_width)
            self.face_cadence = max(1, int(options.face_cadence))
            self.parallel_face_inference = bool(options.parallel_face_inference)
            self.non_blocking_face = bool(options.non_blocking_face)
        else:
            self.model_path = model_path
            self.max_num_hands = max_num_hands
            self.min_detection_confidence = min_detection_confidence
            self.min_presence_confidence = min_presence_confidence
            self.min_tracking_confidence = min_tracking_confidence
            self.enable_smoothing = enable_smoothing
            self.inference_width = inference_width
            self.enhance_lighting = enhance_lighting
            self.lighting_mode = lighting_mode
            self.sharpen_finger_edges = sharpen_finger_edges
            self.static_image_mode_on_drift = static_image_mode_on_drift
            self.enable_image_fallback = enable_image_fallback
            self.image_fallback_cooldown_frames = max(0, int(image_fallback_cooldown_frames))
            self.max_coast_frames = int(max_coast_frames)
            self.enforce_bone_rigidity = enforce_bone_rigidity
            self.delegate = delegate
            cpu_threads_opt = cpu_num_threads
            self.enable_face_tracking = bool(enable_face_tracking)
            self.face_model_path = face_model_path
            self.face_inference_width = int(face_inference_width)
            self.face_cadence = max(1, int(face_cadence))
            self.parallel_face_inference = bool(parallel_face_inference)
            self.non_blocking_face = bool(non_blocking_face)

        self.cpu_num_threads: int = (
            int(cpu_threads_opt)
            if cpu_threads_opt is not None
            else max(2, min(8, (os.cpu_count() or 4) // 2))
        )
        self.active_delegate: str = "none"
        self._resolved_hand_model: Optional[str] = None
        self._tasks_use_gpu: bool = False

        self.stabilizer: Optional[HandStabilizer] = (
            HandStabilizer(
                mode=smoothing_mode,
                alpha_slow=alpha_slow,
                alpha_fast=alpha_fast,
            )
            if self.enable_smoothing
            else None
        )

        self.kinematics: HandKinematicsEngine = HandKinematicsEngine()
        self.gesture_state_machines: Dict[str, HandGestureStateMachine] = {
            "Left": HandGestureStateMachine(hand_label="Left", confirm_frames=2, release_frames=2),
            "Right": HandGestureStateMachine(hand_label="Right", confirm_frames=2, release_frames=2),
        }

        self._tracks: Dict[str, _HandTrackState] = {
            "Left": _HandTrackState("Left"),
            "Right": _HandTrackState("Right"),
        }

        self._frame_count: int = 0
        self._last_timestamp_ms: int = 0
        self.active_backend_name: str = "none"
        self.redetect_trigger_count: int = 0
        self._last_image_fallback_frame: int = -10_000
        self._clahe_y = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._gamma_lut_cache: Dict[int, np.ndarray] = {}

        self._tasks_landmarker_video: Any = None
        self._tasks_landmarker_image: Any = None
        self._solutions_hands: Any = None
        self._rtmpose_backend: Optional[RTMPoseBackend] = None
        self._rtmpose_init_attempted: bool = False

        self._face_tracker: Optional[FaceContextTracker] = None
        self._face_executor: Optional[ThreadPoolExecutor] = None
        self._pending_face_future: Optional[Future[Tuple[Optional[FaceContextData], float]]] = None
        self._cached_face: Optional[FaceContextData] = None
        self._cached_face_latency_ms: float = 0.0

        self._init_backend(preferred_backend)

        if self.enable_face_tracking:
            # Keep Face on CPU when Hands use GPU in auto mode to avoid GPU queue contention.
            face_delegate: Literal["auto", "gpu", "cpu"] = (
                "cpu" if (self.delegate == "auto" and self._tasks_use_gpu) else self.delegate
            )
            self._face_tracker = FaceContextTracker(
                model_path=self.face_model_path,
                face_inference_width=self.face_inference_width,
                enable_smoothing=self.enable_smoothing,
                delegate=face_delegate,
            )
            if self.parallel_face_inference and self._face_tracker.is_available:
                self._face_executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="SignVisionFace",
                )

    @property
    def _tasks_landmarker(self) -> Any:
        return self._tasks_landmarker_video

    def _build_hand_base_options(self, resolved_model: str, use_gpu: bool) -> Any:
        from mediapipe.tasks import python

        if use_gpu:
            return python.BaseOptions(
                model_asset_path=resolved_model,
                delegate=python.BaseOptions.Delegate.GPU,
            )
        kwargs: Dict[str, Any] = {
            "model_asset_path": resolved_model,
            "delegate": python.BaseOptions.Delegate.CPU,
        }
        try:
            return python.BaseOptions(**kwargs, cpu_num_threads=self.cpu_num_threads)
        except TypeError:
            return python.BaseOptions(**kwargs)

    def _ensure_tasks_landmarker_image(self) -> Any:
        """Lazily instantiates the IMAGE-mode palm recovery landmarker only when needed."""
        if self._tasks_landmarker_image is not None:
            return self._tasks_landmarker_image
        if self._resolved_hand_model is None:
            return None
        try:
            from mediapipe.tasks.python import vision

            base_options = self._build_hand_base_options(self._resolved_hand_model, use_gpu=self._tasks_use_gpu)
            options_image = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_hands=self.max_num_hands,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=self.min_presence_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._tasks_landmarker_image = vision.HandLandmarker.create_from_options(options_image)
        except Exception as exc:
            logger.debug("Lazy IMAGE fallback landmarker unavailable: %s", exc)
            self._tasks_landmarker_image = None
        return self._tasks_landmarker_image

    def _ensure_rtmpose_backend(self) -> Optional[RTMPoseBackend]:
        """Lazily instantiates RTMPoseBackend only when explicitly requested or required."""
        if self._rtmpose_backend is None and not self._rtmpose_init_attempted:
            self._rtmpose_init_attempted = True
            try:
                self._rtmpose_backend = RTMPoseBackend()
            except Exception as e:
                logger.warning("RTMPose backend could not be initialized: %s", e)
                self._rtmpose_backend = None

        if self._rtmpose_backend is not None and self._rtmpose_backend.is_available:
            return self._rtmpose_backend
        return None

    def _init_backend(self, preferred: str) -> None:
        """Initializes vision backend with automatic fallback."""
        pref = preferred.lower()

        if pref == "rtmpose":
            backend = self._ensure_rtmpose_backend()
            if backend is not None:
                self.active_backend_name = "rtmpose"
                logger.info("Initialized RTMPose SimCC hand tracking backend successfully.")
                return
            else:
                logger.warning("RTMPose requested but unavailable. Falling back to MediaPipe.")
                pref = "auto"

        if pref == "solutions":
            try:
                import mediapipe as mp

                if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                    mp_hands = mp.solutions.hands
                    self._solutions_hands = mp_hands.Hands(
                        static_image_mode=False,
                        max_num_hands=self.max_num_hands,
                        min_detection_confidence=self.min_detection_confidence,
                        min_tracking_confidence=self.min_tracking_confidence,
                    )
                    self.active_backend_name = "solutions"
                    logger.info("Initialized MediaPipe Solutions Hands backend successfully.")
                    return
                else:
                    logger.info("MediaPipe legacy 'solutions' not present in installed version. Falling back to Tasks.")
                    pref = "tasks"
            except Exception as e:
                logger.warning("Solutions backend error: %s. Falling back to Tasks.", e)
                pref = "tasks"

        if pref in ("auto", "tasks", "mediapipe"):
            try:
                resolved_model = ensure_model_asset(self.model_path or "models/hand_landmarker.task")
                if resolved_model is not None:
                    from mediapipe.tasks.python import vision

                    self._resolved_hand_model = resolved_model
                    force_cpu = os.environ.get("SIGN_VISION_CPU_ONLY") == "1"
                    try_gpu = (self.delegate == "gpu") or (self.delegate == "auto" and not force_cpu)

                    if try_gpu:
                        try:
                            base_options = self._build_hand_base_options(resolved_model, use_gpu=True)
                            options_video = vision.HandLandmarkerOptions(
                                base_options=base_options,
                                running_mode=vision.RunningMode.VIDEO,
                                num_hands=self.max_num_hands,
                                min_hand_detection_confidence=self.min_detection_confidence,
                                min_hand_presence_confidence=self.min_presence_confidence,
                                min_tracking_confidence=self.min_tracking_confidence,
                            )
                            self._tasks_landmarker_video = vision.HandLandmarker.create_from_options(options_video)
                            self._tasks_use_gpu = True
                            self.active_delegate = "gpu"
                            self.active_backend_name = "tasks"
                            logger.info("Initialized MediaPipe Tasks (GPU, lazy IMAGE fallback) successfully.")
                            return
                        except Exception as gpu_exc:
                            logger.info(
                                "HandLandmarker GPU delegate unavailable (%s); falling back to CPU XNNPACK (%d threads).",
                                gpu_exc,
                                self.cpu_num_threads,
                            )

                    base_options = self._build_hand_base_options(resolved_model, use_gpu=False)
                    options_video = vision.HandLandmarkerOptions(
                        base_options=base_options,
                        running_mode=vision.RunningMode.VIDEO,
                        num_hands=self.max_num_hands,
                        min_hand_detection_confidence=self.min_detection_confidence,
                        min_hand_presence_confidence=self.min_presence_confidence,
                        min_tracking_confidence=self.min_tracking_confidence,
                    )
                    self._tasks_landmarker_video = vision.HandLandmarker.create_from_options(options_video)
                    self._tasks_use_gpu = False
                    self.active_delegate = f"cpu-{self.cpu_num_threads}t"
                    self.active_backend_name = "tasks"
                    logger.info(
                        "Initialized MediaPipe Tasks (CPU %d threads, lazy IMAGE fallback) successfully.",
                        self.cpu_num_threads,
                    )
                    return
            except Exception as e:
                logger.warning("MediaPipe Tasks backend initialization failed (%s). Falling back to RTMPose.", e)

        backend = self._ensure_rtmpose_backend()
        if backend is not None:
            self.active_backend_name = "rtmpose"
            logger.info("Falling back to RTMPose backend.")
            return

        if self._tasks_landmarker_video is None and self._solutions_hands is None:
            raise RuntimeError("Failed to initialize any hand tracking backend (Tasks, Solutions, or RTMPose).")

    def switch_backend(self, backend: Optional[str] = None) -> str:
        """Dynamically switches tracking backend between MediaPipe Tasks Hybrid and RTMPose SimCC."""
        if backend is None:
            if self.active_backend_name in ("tasks", "solutions", "mediapipe"):
                target = "rtmpose"
            else:
                target = "tasks"
        else:
            target = backend.lower()

        if target == "rtmpose":
            rtmpose = self._ensure_rtmpose_backend()
            if rtmpose is not None:
                self.active_backend_name = "rtmpose"
                logger.info("Switched active backend to RTMPose SimCC.")
            else:
                logger.warning("RTMPose backend is not available. Remaining on %s.", self.active_backend_name)
        elif target in ("tasks", "mediapipe", "auto"):
            if self._tasks_landmarker_video is not None:
                self.active_backend_name = "tasks"
                logger.info("Switched active backend to MediaPipe Tasks Hybrid.")
            elif self._solutions_hands is not None:
                self.active_backend_name = "solutions"
                logger.info("Switched active backend to MediaPipe Solutions.")
            else:
                self._init_backend(preferred="tasks")

        return self.active_backend_name

    def _get_gamma_lut(self, gamma: float) -> np.ndarray:
        """Returns a cached 256-entry uint8 LUT for fast sub-millisecond gamma correction."""
        key = int(round(float(np.clip(gamma, 0.50, 2.20)) * 20.0))
        lut = self._gamma_lut_cache.get(key)
        if lut is None:
            g = key / 20.0
            inv_g = 1.0 / max(g, 1e-3)
            lut = np.array(
                [int(np.clip(((i / 255.0) ** inv_g) * 255.0, 0, 255)) for i in range(256)],
                dtype=np.uint8,
            )
            self._gamma_lut_cache[key] = lut
        return lut

    def _enhance_frame_lighting(self, bgr: np.ndarray) -> np.ndarray:
        """Apply fast luminance enhancement before landmark inference."""
        if self.lighting_mode == "linear":
            return self._fast_enhance_lighting(bgr)

        if self.lighting_mode == "clahe_y":
            ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
            y_eq = self._clahe_y.apply(y_ch)
            return cv2.cvtColor(cv2.merge((y_eq, cr_ch, cb_ch)), cv2.COLOR_YCrCb2BGR)

        sample = bgr[::4, ::4]
        mean_luma = float(np.mean(sample))
        if 105.0 <= mean_luma <= 165.0:
            return bgr
        if mean_luma < 105.0:
            gamma = float(np.clip(1.0 + (105.0 - mean_luma) / 110.0, 1.05, 1.75))
        else:
            gamma = float(np.clip(1.0 - (mean_luma - 165.0) / 180.0, 0.70, 0.95))
        return cv2.LUT(bgr, self._get_gamma_lut(gamma))

    def cycle_lighting_mode(self) -> str:
        """Cycles lighting enhancement: OFF -> AUTO_GAMMA -> CLAHE_Y -> OFF."""
        if not self.enhance_lighting:
            self.enhance_lighting = True
            self.lighting_mode = "auto_gamma"
            return "AUTO_GAMMA"
        if self.lighting_mode == "auto_gamma":
            self.lighting_mode = "clahe_y"
            return "CLAHE_Y"
        self.enhance_lighting = False
        self.lighting_mode = "auto_gamma"
        return "OFF"

    @staticmethod
    def _fast_enhance_lighting(bgr: np.ndarray) -> np.ndarray:
        """Fast 0.3ms contrast and luminance auto-stretch."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean, std = cv2.meanStdDev(gray)
        alpha = float(np.clip(45.0 / max(float(std[0][0]), 1e-3), 0.85, 1.6))
        beta = float(128.0 - float(mean[0][0]) * alpha)
        return cv2.convertScaleAbs(bgr, alpha=alpha, beta=beta)

    @staticmethod
    def _apply_edge_sharpening(img_bgr: np.ndarray) -> np.ndarray:
        """Adaptive unsharp masking (disabled by default to prevent webcam ISO chroma noise)."""
        gaussian = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=1.5)
        return cv2.addWeighted(img_bgr, 1.35, gaussian, -0.35, 0)

    @staticmethod
    def _apply_inter_hand_nms(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Suppresses phantom duplicate detections when two skeletons overlay the same physical hand."""
        if len(detections) <= 1:
            return detections

        sorted_dets = sorted(detections, key=lambda d: float(d["confidence"]), reverse=True)
        survivors: List[Dict[str, Any]] = []

        for det in sorted_dets:
            pts = det["landmarks"][:, :2]
            wrist = pts[0]
            is_duplicate = False

            for surv in survivors:
                s_pts = surv["landmarks"][:, :2]
                s_wrist = s_pts[0]

                d_wrist = float(np.linalg.norm(wrist - s_wrist))

                d_pose = float(np.mean(np.linalg.norm(pts - s_pts, axis=1)))

                x1_min, y1_min = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
                x1_max, y1_max = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
                x2_min, y2_min = float(np.min(s_pts[:, 0])), float(np.min(s_pts[:, 1]))
                x2_max, y2_max = float(np.max(s_pts[:, 0])), float(np.max(s_pts[:, 1]))

                inter_w = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min))
                inter_h = max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
                inter_area = inter_w * inter_h
                area1 = max(1e-5, (x1_max - x1_min) * (y1_max - y1_min))
                area2 = max(1e-5, (x2_max - x2_min) * (y2_max - y2_min))
                iou = inter_area / (area1 + area2 - inter_area)

                if (
                    d_pose < 0.045
                    or (d_wrist < 0.05 and d_pose < 0.075)
                    or (iou > 0.70 and d_pose < 0.080)
                ):
                    is_duplicate = True
                    break

            if not is_duplicate:
                survivors.append(det)

        return survivors

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[float] = None,
    ) -> FrameTrackingResult:
        """Processes a single BGR camera frame and returns canonical tracking results."""
        start_time = time.perf_counter()
        self._frame_count += 1
        full_h, full_w = frame_bgr.shape[:2]

        if timestamp_ms is None:
            now_ms = int(time.monotonic_ns() // 1_000_000)
            if now_ms <= self._last_timestamp_ms:
                now_ms = self._last_timestamp_ms + 1
            cur_timestamp_ms = now_ms
        else:
            cur_timestamp_ms = int(timestamp_ms)
            if cur_timestamp_ms <= self._last_timestamp_ms:
                cur_timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = cur_timestamp_ms
        timestamp_sec = cur_timestamp_ms / 1000.0

        if self.inference_width is not None and self.inference_width < full_w:
            inf_w = self.inference_width
            inf_h = int(round(full_h * (inf_w / full_w)))
            small_bgr = cv2.resize(frame_bgr, (inf_w, inf_h), interpolation=cv2.INTER_LINEAR)
        else:
            small_bgr = frame_bgr

        if self.enhance_lighting:
            small_bgr = self._enhance_frame_lighting(small_bgr)

        if self.sharpen_finger_edges:
            small_bgr = self._apply_edge_sharpening(small_bgr)

        rgb_frame = np.ascontiguousarray(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))

        face_active = (
            self.enable_face_tracking
            and self._face_tracker is not None
            and self._face_tracker.is_available
        )
        run_face_this_frame = face_active and ((self._frame_count - 1) % self.face_cadence == 0)
        face_future: Optional[Future[Tuple[Optional[FaceContextData], float]]] = None

        if face_active and self.non_blocking_face and self._face_executor is not None and self._face_tracker is not None:
            if self._pending_face_future is not None and self._pending_face_future.done():
                try:
                    self._cached_face, self._cached_face_latency_ms = self._pending_face_future.result()
                except Exception as exc:
                    logger.debug("Async face tracking error: %s", exc)
                self._pending_face_future = None

            if run_face_this_frame and self._pending_face_future is None:
                self._pending_face_future = self._face_executor.submit(
                    self._face_tracker.process_frame,
                    rgb_frame.copy(),
                    cur_timestamp_ms,
                    (full_h, full_w),
                )
        elif run_face_this_frame and self._face_executor is not None and self._face_tracker is not None:
            face_future = self._face_executor.submit(
                self._face_tracker.process_frame,
                rgb_frame,
                cur_timestamp_ms,
                (full_h, full_w),
            )

        raw_detections = self._run_detection(rgb_frame, cur_timestamp_ms, small_bgr)

        left_det, right_det = self._associate_and_stabilize_hands(raw_detections, timestamp_sec)

        left_hand = self._build_hand_data(left_det, "Left", (full_h, full_w), timestamp_sec)
        right_hand = self._build_hand_data(right_det, "Right", (full_h, full_w), timestamp_sec)

        face_data: Optional[FaceContextData] = None
        face_latency_ms = 0.0
        if face_active and self.non_blocking_face and self._face_executor is not None:
            if self._pending_face_future is not None and self._pending_face_future.done():
                try:
                    self._cached_face, self._cached_face_latency_ms = self._pending_face_future.result()
                except Exception as exc:
                    logger.debug("Async face tracking error: %s", exc)
                self._pending_face_future = None
            face_data = self._cached_face
            face_latency_ms = self._cached_face_latency_ms
        elif face_future is not None:
            face_data, face_latency_ms = face_future.result()
            self._cached_face = face_data
            self._cached_face_latency_ms = face_latency_ms
        elif run_face_this_frame and self._face_tracker is not None:
            face_data, face_latency_ms = self._face_tracker.process_frame(
                rgb_frame, cur_timestamp_ms, (full_h, full_w)
            )
            self._cached_face = face_data
            self._cached_face_latency_ms = face_latency_ms
        elif face_active:
            face_data = self._cached_face
            face_latency_ms = self._cached_face_latency_ms

        left_face_rel: Optional[HandFaceRelation] = (
            compute_hand_face_relation(left_hand, face_data, (full_h, full_w))
            if (left_hand is not None and face_data is not None)
            else None
        )
        right_face_rel: Optional[HandFaceRelation] = (
            compute_hand_face_relation(right_hand, face_data, (full_h, full_w))
            if (right_hand is not None and face_data is not None)
            else None
        )

        presence_mask = (1 if left_hand is not None else 0, 1 if right_hand is not None else 0)
        feature_vector = build_feature_vector(
            left_hand,
            right_hand,
            face=face_data,
            left_face_relation=left_face_rel,
            right_face_relation=right_face_rel,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        active_left = left_hand.confirmed_gesture if left_hand is not None else "none"
        active_right = right_hand.confirmed_gesture if right_hand is not None else "none"

        return FrameTrackingResult(
            frame_index=self._frame_count,
            timestamp_ms=float(cur_timestamp_ms),
            inference_latency_ms=float(latency_ms),
            left_hand=left_hand,
            right_hand=right_hand,
            presence_mask=presence_mask,
            feature_vector=feature_vector,
            active_left_gesture=active_left,
            active_right_gesture=active_right,
            active_backend=self.active_backend_name,
            schema_version=SCHEMA_VERSION,
            face=face_data,
            left_face_relation=left_face_rel,
            right_face_relation=right_face_rel,
            face_latency_ms=float(face_latency_ms),
        )

    def _run_detection(
        self, rgb_frame: np.ndarray, timestamp_ms: int, small_bgr: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Executes active backend and extracts raw screen and metric world landmarks."""
        if self.active_backend_name == "rtmpose" and self._rtmpose_backend is not None:
            results = self._rtmpose_backend.detect(small_bgr, timestamp_ms)
            return self._apply_inter_hand_nms(results)

        if self.active_backend_name == "tasks" and self._tasks_landmarker_video is not None:
            import mediapipe as mp

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            expected_hands = sum(1 for t in self._tracks.values() if t.is_locked and t.coast_count == 0)
            high_velocity = any(t.is_locked and t.wrist_velocity > 0.80 for t in self._tracks.values())

            detection = self._tasks_landmarker_video.detect_for_video(mp_image, timestamp_ms)
            detected_hands = len(detection.hand_landmarks) if detection.hand_landmarks else 0

            low_confidence = False
            if detection.handedness:
                for h_list in detection.handedness:
                    if h_list and h_list[0].score < 0.55:
                        low_confidence = True
                        break

            hand_count_dropped = expected_hands > 0 and detected_hands < expected_hands
            high_velocity_loss = high_velocity and (detected_hands == 0 or low_confidence)
            cooldown_elapsed = (self._frame_count - self._last_image_fallback_frame) >= self.image_fallback_cooldown_frames

            trigger_full_frame = (
                self.enable_image_fallback
                and cooldown_elapsed
                and (hand_count_dropped or high_velocity_loss)
            )

            if trigger_full_frame:
                img_landmarker = self._ensure_tasks_landmarker_image()
                if img_landmarker is not None:
                    self._last_image_fallback_frame = self._frame_count
                    image_detection = img_landmarker.detect(mp_image)
                    if image_detection.hand_landmarks and len(image_detection.hand_landmarks) >= detected_hands:
                        detection = image_detection
                        self.redetect_trigger_count += 1
                        logger.debug(
                            "Fast-motion full-frame palm detector triggered (expected=%d, video_det=%d, full_det=%d)",
                            expected_hands,
                            detected_hands,
                            len(image_detection.hand_landmarks),
                        )

            results: List[Dict[str, Any]] = []
            if detection.hand_landmarks:
                for idx, landmarks in enumerate(detection.hand_landmarks):
                    handedness_cat = (
                        detection.handedness[idx][0]
                        if idx < len(detection.handedness) and len(detection.handedness[idx]) > 0
                        else None
                    )
                    label = handedness_cat.category_name if handedness_cat else "Right"
                    score = float(handedness_cat.score) if handedness_cat else 0.9

                    coords = np.empty((LANDMARK_COUNT, 3), dtype=np.float32)
                    for i, lm in enumerate(landmarks):
                        coords[i, 0] = lm.x
                        coords[i, 1] = lm.y
                        coords[i, 2] = lm.z

                    world_coords = np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
                    if detection.hand_world_landmarks and idx < len(detection.hand_world_landmarks):
                        for i, wlm in enumerate(detection.hand_world_landmarks[idx]):
                            world_coords[i, 0] = wlm.x
                            world_coords[i, 1] = wlm.y
                            world_coords[i, 2] = wlm.z
                    else:
                        world_coords = (coords - coords[0:1, :]) * 0.20

                    results.append({
                        "handedness": label,
                        "confidence": score,
                        "landmarks": coords,
                        "world_landmarks": world_coords,
                    })

            return self._apply_inter_hand_nms(results)

        if self.active_backend_name == "solutions" and self._solutions_hands is not None:
            detection = self._solutions_hands.process(rgb_frame)
            results = []
            if detection.multi_hand_landmarks:
                for idx, landmarks in enumerate(detection.multi_hand_landmarks):
                    handedness_class = (
                        detection.multi_handedness[idx].classification[0]
                        if detection.multi_handedness and idx < len(detection.multi_handedness)
                        else None
                    )
                    label = handedness_class.label if handedness_class else "Right"
                    score = float(handedness_class.score) if handedness_class else 0.9

                    coords = np.empty((LANDMARK_COUNT, 3), dtype=np.float32)
                    for i, lm in enumerate(landmarks.landmark):
                        coords[i, 0] = lm.x
                        coords[i, 1] = lm.y
                        coords[i, 2] = lm.z

                    world_coords = np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
                    if (
                        hasattr(detection, "multi_hand_world_landmarks")
                        and detection.multi_hand_world_landmarks
                        and idx < len(detection.multi_hand_world_landmarks)
                    ):
                        for i, wlm in enumerate(detection.multi_hand_world_landmarks[idx].landmark):
                            world_coords[i, 0] = wlm.x
                            world_coords[i, 1] = wlm.y
                            world_coords[i, 2] = wlm.z
                    else:
                        world_coords = (coords - coords[0:1, :]) * 0.20

                    results.append({
                        "handedness": label,
                        "confidence": score,
                        "landmarks": coords,
                        "world_landmarks": world_coords,
                    })

            return self._apply_inter_hand_nms(results)

        return []

    def _compute_track_cost(
        self,
        track: _HandTrackState,
        det: Dict[str, Any],
        timestamp_sec: float,
    ) -> float:
        """Computes matching cost between an active track and a candidate detection.

        Cost Components:
        - Kalman / Kinematic predicted palm center distance (w1 = 0.60)
        - Handedness classification agreement (w2 = 0.25)
        - Anatomical wrist-to-MCP orientation vector continuity (w3 = 0.15)
        """
        det_pts = det["landmarks"][:, :2]
        det_center = (det_pts[0] + det_pts[9]) / 2.0
        det_v_palm = det_pts[9] - det_pts[0]
        det_v_norm = det_v_palm / (np.linalg.norm(det_v_palm) + 1e-6)

        dt = max(timestamp_sec - track.last_timestamp_sec, 0.016)
        pred_center = track.last_palm_center + track.palm_velocity_vec * dt
        dist_center = float(np.linalg.norm(pred_center - det_center))
        w1_cost = min(dist_center / 0.40, 1.0)

        det_hand = det["handedness"]
        w2_cost = 0.0 if det_hand == track.handedness else 1.0

        if track.last_palm_orientation is not None:
            cos_sim = float(np.dot(track.last_palm_orientation, det_v_norm))
            w3_cost = float(np.clip((1.0 - cos_sim) / 2.0, 0.0, 1.0))
        else:
            w3_cost = 0.0

        return float(0.60 * w1_cost + 0.25 * w2_cost + 0.15 * w3_cost)

    def _associate_and_stabilize_hands(
        self,
        detections: List[Dict[str, Any]],
        timestamp_sec: float = 0.0,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Bipartite Hungarian / Optimal Assignment with Kinematic Trajectory & Anatomical Continuity."""
        if not detections:
            return None, None

        left_track = self._tracks["Left"]
        right_track = self._tracks["Right"]

        if not left_track.is_locked and not right_track.is_locked:
            if len(detections) == 1:
                det = detections[0]
                return (det, None) if det["handedness"] == "Left" else (None, det)

            det0, det1 = detections[0], detections[1]
            if det0["handedness"] != det1["handedness"]:
                left = det0 if det0["handedness"] == "Left" else det1
                right = det1 if det1["handedness"] == "Right" else det0
                return left, right

            c0_x = (det0["landmarks"][0, 0] + det0["landmarks"][9, 0]) / 2.0
            c1_x = (det1["landmarks"][0, 0] + det1["landmarks"][9, 0]) / 2.0
            if c0_x <= c1_x:
                det0["handedness"] = "Left"
                det1["handedness"] = "Right"
                return det0, det1
            else:
                det1["handedness"] = "Left"
                det0["handedness"] = "Right"
                return det1, det0

        if left_track.is_locked != right_track.is_locked:
            locked_track = left_track if left_track.is_locked else right_track
            free_side = "Right" if locked_track.handedness == "Left" else "Left"

            if len(detections) == 1:
                det = detections[0]
                cost = self._compute_track_cost(locked_track, det, timestamp_sec)
                if cost < 0.65:
                    det["handedness"] = locked_track.handedness
                    return (det, None) if locked_track.handedness == "Left" else (None, det)
                else:
                    return (det, None) if det["handedness"] == "Left" else (None, det)

            det0, det1 = detections[0], detections[1]
            c0 = self._compute_track_cost(locked_track, det0, timestamp_sec)
            c1 = self._compute_track_cost(locked_track, det1, timestamp_sec)

            if c0 <= c1:
                det0["handedness"] = locked_track.handedness
                det1["handedness"] = free_side
                return (det0, det1) if locked_track.handedness == "Left" else (det1, det0)
            else:
                det1["handedness"] = locked_track.handedness
                det0["handedness"] = free_side
                return (det1, det0) if locked_track.handedness == "Left" else (det0, det1)

        if len(detections) == 1:
            det = detections[0]
            c_left = self._compute_track_cost(left_track, det, timestamp_sec)
            c_right = self._compute_track_cost(right_track, det, timestamp_sec)

            if c_left < c_right and c_left < 0.70:
                det["handedness"] = "Left"
                return det, None
            elif c_right <= c_left and c_right < 0.70:
                det["handedness"] = "Right"
                return None, det
            else:
                return (det, None) if det["handedness"] == "Left" else (None, det)

        det0, det1 = detections[0], detections[1]
        c0_left = self._compute_track_cost(left_track, det0, timestamp_sec)
        c1_right = self._compute_track_cost(right_track, det1, timestamp_sec)
        cost_option_a = c0_left + c1_right

        c1_left = self._compute_track_cost(left_track, det1, timestamp_sec)
        c0_right = self._compute_track_cost(right_track, det0, timestamp_sec)
        cost_option_b = c1_left + c0_right

        if cost_option_a <= cost_option_b:
            det0["handedness"] = "Left"
            det1["handedness"] = "Right"
            return det0, det1
        else:
            det1["handedness"] = "Left"
            det0["handedness"] = "Right"
            return det1, det0

    def _build_hand_data(
        self,
        det: Optional[Dict[str, Any]],
        handedness: Literal["Left", "Right"],
        image_shape: Tuple[int, int],
        timestamp_sec: float,
    ) -> Optional[SingleHandData]:
        """Constructs SingleHandData with Source Smoothing, Kinematics & Velocity Extrapolation Coasting."""
        track = self._tracks[handedness]
        full_h, full_w = image_shape

        if det is not None:
            raw_coords = det["landmarks"].astype(np.float32, copy=True)
            raw_world = det.get("world_landmarks", np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)).astype(np.float32, copy=True)
            conf = float(det["confidence"])

            if self.static_image_mode_on_drift and conf < 0.40:
                track.consecutive_flip_count = 0

            if self.stabilizer is not None:
                smoothed_raw = self.stabilizer.filter_raw(raw_coords, handedness, timestamp_sec)
                smoothed_world = self.stabilizer.filter_world(raw_world, handedness, timestamp_sec)
            else:
                smoothed_raw = raw_coords
                smoothed_world = raw_world

            _, kinematics = self.kinematics.extract_kinematics(
                smoothed_raw,
                handedness=handedness,
                enforce_rigidity=self.enforce_bone_rigidity,
                world_landmarks=smoothed_world,
            )

            dt = max(timestamp_sec - track.last_timestamp_sec, 0.001)
            if track.is_locked and track.last_raw_smoothed is not None:
                wrist_diff = smoothed_raw[0, :2] - track.last_raw_smoothed[0, :2]
                track.wrist_velocity = float(np.linalg.norm(wrist_diff) / dt)
                track.palm_velocity_vec = (wrist_diff / dt).astype(np.float32)
                track.joint_velocities = ((smoothed_raw - track.last_raw_smoothed) / dt).astype(np.float32)
            else:
                track.wrist_velocity = 0.0
                track.palm_velocity_vec = np.zeros(2, dtype=np.float32)
                track.joint_velocities = np.zeros_like(smoothed_raw)

            track.is_locked = True
            track.coast_count = 0
            track.last_raw_smoothed = smoothed_raw.copy()
            track.last_world_smoothed = smoothed_world.copy()
            track.last_wrist_norm = smoothed_raw[0, :2].copy()
            track.last_palm_center = (smoothed_raw[0, :2] + smoothed_raw[9, :2]) / 2.0
            v_palm = smoothed_raw[9, :2] - smoothed_raw[0, :2]
            track.last_palm_orientation = (v_palm / (np.linalg.norm(v_palm) + 1e-6)).astype(np.float32)
            track.last_confidence = conf
            track.last_timestamp_sec = timestamp_sec
            track.last_curls = kinematics.finger_curls.copy()
            track.last_splays = kinematics.finger_splays.copy()
            track.last_pinches = kinematics.pinch_distances.copy()

            pixel_coords = np.empty((LANDMARK_COUNT, 2), dtype=np.int32)
            pixel_coords[:, 0] = np.clip(np.round(smoothed_raw[:, 0] * full_w), 0, full_w - 1).astype(np.int32)
            pixel_coords[:, 1] = np.clip(np.round(smoothed_raw[:, 1] * full_h), 0, full_h - 1).astype(np.int32)

            norm_coords = normalize_landmarks(smoothed_raw)

            bbox = compute_bounding_box(pixel_coords, image_shape)

            confirmed_g, g_state = self.gesture_state_machines[handedness].process(
                binary_mask=kinematics.binary_mask,
                finger_curls=kinematics.finger_curls,
                pinch_distances=kinematics.pinch_distances,
                tilt_angle_deg=kinematics.tilt_angle_deg,
            )

            return SingleHandData(
                handedness=handedness,
                confidence=conf,
                raw_landmarks=smoothed_raw,
                pixel_landmarks=pixel_coords,
                normalized_landmarks=norm_coords,
                bounding_box=bbox,
                world_landmarks=smoothed_world,
                finger_curls=kinematics.finger_curls,
                finger_splays=kinematics.finger_splays,
                pinch_distances=kinematics.pinch_distances,
                is_coasting=False,
                binary_mask=kinematics.binary_mask,
                tilt_angle_deg=kinematics.tilt_angle_deg,
                confirmed_gesture=confirmed_g.value,
                gesture_state=g_state,
            )

        if track.is_locked and track.last_raw_smoothed is not None:
            if track.wrist_velocity <= 0.40 and track.coast_count < self.max_coast_frames:
                track.coast_count += 1
                dt = max(timestamp_sec - track.last_timestamp_sec, 0.016)

                if track.joint_velocities is not None:
                    coasting_raw = np.clip(
                        track.last_raw_smoothed + 0.5 * track.joint_velocities * dt,
                        0.0,
                        1.0,
                    ).astype(np.float32)
                else:
                    coasting_raw = track.last_raw_smoothed.copy()

                coasting_world = (
                    track.last_world_smoothed.copy()
                    if track.last_world_smoothed is not None
                    else np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
                )
                decayed_conf = float(track.last_confidence * 0.70)

                pixel_coords = np.empty((LANDMARK_COUNT, 2), dtype=np.int32)
                pixel_coords[:, 0] = np.clip(np.round(coasting_raw[:, 0] * full_w), 0, full_w - 1).astype(np.int32)
                pixel_coords[:, 1] = np.clip(np.round(coasting_raw[:, 1] * full_h), 0, full_h - 1).astype(np.int32)

                norm_coords = normalize_landmarks(coasting_raw)
                bbox = compute_bounding_box(pixel_coords, image_shape)

                curls = track.last_curls if track.last_curls is not None else np.zeros(5, dtype=np.float32)
                splays = track.last_splays if track.last_splays is not None else np.zeros(4, dtype=np.float32)
                pinches = track.last_pinches if track.last_pinches is not None else np.zeros(4, dtype=np.float32)

                active_g = self.gesture_state_machines[handedness].active_gesture.value
                g_state = self.gesture_state_machines[handedness].state.value

                return SingleHandData(
                    handedness=handedness,
                    confidence=decayed_conf,
                    raw_landmarks=coasting_raw,
                    pixel_landmarks=pixel_coords,
                    normalized_landmarks=norm_coords,
                    bounding_box=bbox,
                    world_landmarks=coasting_world,
                    finger_curls=curls,
                    finger_splays=splays,
                    pinch_distances=pinches,
                    is_coasting=True,
                    binary_mask=0,
                    tilt_angle_deg=0.0,
                    confirmed_gesture=active_g,
                    gesture_state=g_state,
                )

            track.reset()
            self.gesture_state_machines[handedness].reset()
            if self.stabilizer is not None:
                self.stabilizer.register_missing(handedness)

        return None

    def draw_overlays(
        self,
        frame_bgr: np.ndarray,
        result: FrameTrackingResult,
        draw_hud: bool = True,
        camera_fps: float = 0.0,
        draw_kinematics: bool = True,
        show_face: bool = True,
        show_hands: bool = True,
        in_place: bool = False,
    ) -> np.ndarray:
        """Renders skeletal hand landmarks, selective face context, proximity tethers, and HUD."""
        annotated = frame_bgr if in_place else frame_bgr.copy()
        h, w = annotated.shape[:2]

        if show_face and result.face is not None:
            axis_col = (145, 190, 185)
            if result.face.has_full_mesh and result.face.mesh_pixel_landmarks is not None:
                mpts = result.face.mesh_pixel_landmarks
                face_polys = [mpts[list(chain)] for chain in _FACE_POLYLINE_CHAINS]
                cv2.polylines(annotated, face_polys, False, axis_col, 1, cv2.LINE_AA)

                for idx_m in FACE_KEY_LOCAL_INDICES:
                    pt = (int(mpts[idx_m, 0]), int(mpts[idx_m, 1]))
                    fill = (0, 230, 255) if idx_m == 17 else (195, 238, 150)
                    cv2.circle(annotated, pt, 3, fill, -1, cv2.LINE_AA)
            else:
                fpts = result.face.pixel_anchors
                midline_pairs = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (6, 2), (2, 7))
                for a_idx, b_idx in midline_pairs:
                    p1 = (int(fpts[a_idx, 0]), int(fpts[a_idx, 1]))
                    p2 = (int(fpts[b_idx, 0]), int(fpts[b_idx, 1]))
                    cv2.line(annotated, p1, p2, axis_col, 1, cv2.LINE_AA)

                for idx_a in range(len(fpts)):
                    pt = (int(fpts[idx_a, 0]), int(fpts[idx_a, 1]))
                    r_dot = 4 if idx_a == 2 else 3
                    fill = (0, 230, 255) if idx_a == 2 else (190, 235, 130)
                    cv2.circle(annotated, pt, r_dot, fill, -1, cv2.LINE_AA)

            for rel in (result.left_face_relation, result.right_face_relation):
                if rel is None or rel.closest_distance >= 0.85:
                    continue
                is_contact = rel.closest_distance < 0.30
                tether_col = (60, 240, 120) if is_contact else (0, 210, 255)
                thickness = 2 if is_contact else 1
                hp = rel.closest_hand_point_px
                fp = rel.closest_face_point_px
                cv2.line(annotated, hp, fp, tether_col, thickness, cv2.LINE_AA)
                cv2.circle(annotated, hp, 4, tether_col, -1, cv2.LINE_AA)
                cv2.circle(annotated, fp, 5, (60, 245, 120), -1, cv2.LINE_AA)

                mx = int((hp[0] + fp[0]) * 0.5)
                my = max(18, int((hp[1] + fp[1]) * 0.5) - 6)
                zone_tag = rel.closest_zone.upper() if rel.closest_zone != "away" else "NEAR"
                badge = f"{rel.handedness[0]}->{zone_tag} {rel.closest_distance:.2f}"
                cv2.putText(annotated, badge, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 10, 10), 3, cv2.LINE_AA)
                cv2.putText(annotated, badge, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.40, tether_col, 1, cv2.LINE_AA)

        colors = {
            "Left": {"bone": (255, 210, 0), "joint": (255, 255, 100), "wrist": (200, 255, 0), "text": (255, 220, 50)},
            "Right": {"bone": (40, 140, 255), "joint": (100, 180, 255), "wrist": (0, 120, 255), "text": (60, 160, 255)},
            "Coasting": {"bone": (0, 220, 255), "joint": (100, 240, 255), "wrist": (0, 200, 255), "text": (0, 230, 255)},
        }

        for hand_data in ((result.left_hand, result.right_hand) if show_hands else ()):
            if hand_data is None:
                continue

            pal = colors["Coasting"] if hand_data.is_coasting else colors[hand_data.handedness]
            pts = hand_data.pixel_landmarks

            line_thickness = 1 if hand_data.is_coasting else 2
            hand_polys = [pts[list(chain)] for chain in _HAND_POLYLINE_CHAINS]
            cv2.polylines(annotated, hand_polys, False, pal["bone"], line_thickness, cv2.LINE_AA)

            if draw_kinematics:
                mcp_indices = (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
                tip_indices = (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
                for m_idx, t_idx in zip(mcp_indices, tip_indices):
                    p_mcp = (int(pts[m_idx, 0]), int(pts[m_idx, 1]))
                    p_tip = (int(pts[t_idx, 0]), int(pts[t_idx, 1]))
                    p_ext = (p_tip[0] + int((p_tip[0] - p_mcp[0]) * 0.35), p_tip[1] + int((p_tip[1] - p_mcp[1]) * 0.35))
                    cv2.line(annotated, p_tip, p_ext, (0, 255, 200), 1, cv2.LINE_AA)
                    cv2.circle(annotated, p_ext, 2, (0, 255, 200), -1, cv2.LINE_AA)

            for i in range(LANDMARK_COUNT):
                pt = (int(pts[i, 0]), int(pts[i, 1]))
                radius = 5 if i == 0 else 3
                c = pal["wrist"] if i == 0 else pal["joint"]
                cv2.circle(annotated, pt, radius, c, -1, cv2.LINE_AA)

            x_min, y_min, x_max, y_max = hand_data.bounding_box
            cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), pal["bone"], 1, cv2.LINE_AA)

            accent_len = max(8, min(20, (x_max - x_min) // 5))
            for cx, cy in ((x_min, y_min), (x_max, y_min), (x_min, y_max), (x_max, y_max)):
                dx = accent_len if cx == x_min else -accent_len
                dy = accent_len if cy == y_min else -accent_len
                cv2.line(annotated, (cx, cy), (cx + dx, cy), pal["text"], 2, cv2.LINE_AA)
                cv2.line(annotated, (cx, cy), (cx, cy + dy), pal["text"], 2, cv2.LINE_AA)

            state_tag = "[COASTING]" if hand_data.is_coasting else f"{int(hand_data.confidence * 100)}%"
            label_text = f"{hand_data.handedness} {state_tag}"
            label_y = max(20, y_min - 6)
            cv2.putText(annotated, label_text, (x_min, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (10, 10, 10), 3, cv2.LINE_AA)
            cv2.putText(annotated, label_text, (x_min, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, pal["text"], 1, cv2.LINE_AA)

        if draw_hud:
            hud_bg_w, hud_bg_h = 350, 88
            _fill_translucent_rect(annotated, 12, 12, 12 + hud_bg_w, 12 + hud_bg_h, (15, 18, 22), 0.85)
            cv2.rectangle(annotated, (12, 12), (12 + hud_bg_w, 12 + hud_bg_h), (60, 70, 85), 1, cv2.LINE_AA)

            cam_str = f" | Cam: {camera_fps:4.1f} FPS" if camera_fps > 0 else ""
            txt_lat = f"SignVision | {result.inference_latency_ms:4.1f}ms{cam_str}"
            cv2.putText(annotated, txt_lat, (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 240, 200), 1, cv2.LINE_AA)

            l_tag = "L:COASTING" if (result.left_hand and result.left_hand.is_coasting) else ("L:LOCKED" if result.left_hand else "L:--")
            r_tag = "R:COASTING" if (result.right_hand and result.right_hand.is_coasting) else ("R:LOCKED" if result.right_hand else "R:--")
            l_col = (0, 220, 255) if (result.left_hand and result.left_hand.is_coasting) else ((255, 210, 0) if result.left_hand else (120, 130, 140))
            r_col = (0, 220, 255) if (result.right_hand and result.right_hand.is_coasting) else ((40, 140, 255) if result.right_hand else (120, 130, 140))

            cv2.putText(annotated, l_tag, (22, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.44, l_col, 1, cv2.LINE_AA)
            cv2.putText(annotated, r_tag, (160, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.44, r_col, 1, cv2.LINE_AA)

            filter_name = self.stabilizer.mode.upper() if self.stabilizer else "OFF"
            backend_label = "RTMPose" if self.active_backend_name == "rtmpose" else f"MP-{self.active_delegate.upper()}"
            face_tag = "ON" if (self.enable_face_tracking and result.face is not None) else ("WAIT" if self.enable_face_tracking else "OFF")
            rel_active = result.right_face_relation or result.left_face_relation
            zone_hint = f" | Z:{rel_active.closest_zone.upper()}" if (rel_active is not None and rel_active.closest_zone != "away") else ""
            txt_status = f"Eng:{backend_label} | Filt:{filter_name} | Face:{face_tag}{zone_hint}"
            cv2.putText(annotated, txt_status, (22, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 190, 200), 1, cv2.LINE_AA)

        if draw_kinematics and show_face and result.face is not None:
            nmm = result.face.non_manual_markers
            nmm_w, nmm_h = 320, 24
            nx = max(12, w - nmm_w - 12)
            ny = max(12, h - 135 - nmm_h - 18) if result.has_any_hand else max(12, h - nmm_h - 12)
            _fill_translucent_rect(annotated, nx, ny, nx + nmm_w, ny + nmm_h, (12, 15, 20), 0.86)
            cv2.rectangle(annotated, (nx, ny), (nx + nmm_w, ny + nmm_h), (120, 180, 200), 1, cv2.LINE_AA)
            nmm_txt = f"NMM | BROW:{nmm[0]:.2f} MOUTH:{nmm[2]:.2f} YAW:{nmm[4]:+.2f} P:{nmm[5]:+.2f}"
            cv2.putText(annotated, nmm_txt, (nx + 8, ny + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (190, 235, 160), 1, cv2.LINE_AA)

        if draw_kinematics and result.has_any_hand:
            active_hand = result.right_hand if result.right_hand is not None else result.left_hand
            if active_hand is not None and active_hand.finger_curls is not None:
                panel_w, panel_h = 320, 135
                px = max(12, w - panel_w - 12)
                py = max(12, h - panel_h - 12)

                _fill_translucent_rect(annotated, px, py, px + panel_w, py + panel_h, (12, 15, 20), 0.88)
                cv2.rectangle(annotated, (px, py), (px + panel_w, py + panel_h), (0, 200, 160), 1, cv2.LINE_AA)

                g_name = active_hand.confirmed_gesture.upper()
                g_st = active_hand.gesture_state
                hdr_title = f"{active_hand.handedness.upper()}: {g_name} [{g_st}] | M:{active_hand.binary_mask:02d} | T:{active_hand.tilt_angle_deg:+.0f}"
                cv2.putText(annotated, hdr_title, (px + 10, py + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 240, 200), 1, cv2.LINE_AA)

                for f_idx, name in enumerate(FINGER_NAMES):
                    curl = float(active_hand.finger_curls[f_idx])
                    if curl >= 0.65:
                        state_str = "EXTENDED"
                        state_col = (50, 220, 100)
                    elif curl <= 0.35:
                        state_str = "CURLED"
                        state_col = (40, 120, 255)
                    else:
                        state_str = "PARTIAL"
                        state_col = (0, 220, 255)

                    bar_w = 70
                    bar_filled = int(round(curl * bar_w))
                    bx = px + 80
                    by = py + 30 + f_idx * 20

                    cv2.putText(annotated, f"{name[:3].upper()}:", (px + 10, by + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 220), 1, cv2.LINE_AA)
                    cv2.rectangle(annotated, (bx, by + 2), (bx + bar_w, by + 12), (50, 60, 70), -1)
                    if bar_filled > 0:
                        cv2.rectangle(annotated, (bx, by + 2), (bx + bar_filled, by + 12), state_col, -1)
                    cv2.rectangle(annotated, (bx, by + 2), (bx + bar_w, by + 12), (100, 110, 120), 1)

                    desc = f"{int(curl * 100):3d}% ({state_str})"
                    cv2.putText(annotated, desc, (bx + bar_w + 8, by + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, state_col, 1, cv2.LINE_AA)

        return annotated

    def close(self) -> None:
        """Releases underlying vision backends and resources."""
        if self._tasks_landmarker_video is not None:
            try:
                self._tasks_landmarker_video.close()
            except Exception:
                pass
            self._tasks_landmarker_video = None

        if self._tasks_landmarker_image is not None:
            try:
                self._tasks_landmarker_image.close()
            except Exception:
                pass
            self._tasks_landmarker_image = None

        if self._solutions_hands is not None:
            try:
                self._solutions_hands.close()
            except Exception:
                pass
            self._solutions_hands = None

        if self._pending_face_future is not None:
            try:
                self._pending_face_future.cancel()
            except Exception:
                pass
            self._pending_face_future = None

        if self._face_executor is not None:
            try:
                self._face_executor.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            self._face_executor = None

        if self._face_tracker is not None:
            try:
                self._face_tracker.close()
            except Exception:
                pass
            self._face_tracker = None
        self._cached_face = None

        if self._rtmpose_backend is not None:
            try:
                self._rtmpose_backend.close()
            except Exception:
                pass
            self._rtmpose_backend = None
        self._rtmpose_init_attempted = False

        if self.stabilizer is not None:
            self.stabilizer.reset()
        if hasattr(self, "kinematics"):
            self.kinematics.reset()
        for track in self._tracks.values():
            track.reset()
        for gsm in self.gesture_state_machines.values():
            gsm.reset()

    def __enter__(self) -> SignHandTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
