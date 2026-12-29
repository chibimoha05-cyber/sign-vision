"""Headless-capable real-time tracking, translation, MJPEG streaming, and robot telemetry service."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from sign_vision import __version__
from sign_vision.capture import ThreadedCamera
from sign_vision.engine import SignHandTracker
from sign_vision.runtime import AsyncTrackerWorker
from sign_vision.schema import SCHEMA_VERSION, TOTAL_FEATURE_DIM
from sign_vision.translation.catalog import IRAQI_SIGN_CATALOG, SignSpec
from sign_vision.translation.classifier import BaseSignClassifier, SequenceSignClassifier, load_sign_classifier
from sign_vision.translation.decoder import DecoderEvent, SentenceBuilder, SpeechHook, TemporalSignDecoder
from sign_vision.translation.iraqi_live import IraqiSignRecognizer, LiveSignState

logger = logging.getLogger(__name__)

_LIVE_SPECS: Tuple[SignSpec, ...] = tuple(s for s in IRAQI_SIGN_CATALOG if s.kind != "idle")
_SPEC_MAP: Dict[str, SignSpec] = {s.label: s for s in IRAQI_SIGN_CATALOG}
_LIVE_LABELS = frozenset(s.label for s in _LIVE_SPECS)


@dataclass
class SignVisionServiceConfig:
    """Configuration for `SignVisionService` (MacBook studio or headless robot node)."""

    camera_id: int = 0
    width: int = 1280
    height: int = 720
    target_fps: int = 30
    inference_width: int = 480
    face_cadence: int = 2
    delegate: str = "auto"
    preferred_backend: str = "auto"
    enable_face_tracking: bool = True
    enhance_lighting: bool = False
    anti_blur_mode: bool = False
    model_dir: Optional[str] = None
    onnx_provider: str = "auto"
    prototypes_path: str = "data/iraqi_signs/personal_templates.npz"
    assets_dir: Optional[str] = None
    capture_dir: str = "data/iraqi_signs"
    confirm_frames: int = 3
    hold_ms: float = 2400.0
    enable_speech: bool = False
    language: str = "ar"
    jpeg_quality: int = 78
    synthetic: bool = False
    allow_backend_mismatch: bool = True


def _resolve_assets_dir(explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit).resolve()
    candidates = (
        Path.cwd() / "assets" / "iraqi_signs",
        Path(__file__).resolve().parents[3] / "assets" / "iraqi_signs",
    )
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def _make_synthetic_demo_frame(width: int, height: int, frame_idx: int) -> np.ndarray:
    """Generates a clean animated diagnostic canvas when running without a physical camera."""
    frame = np.full((height, width, 3), (15, 20, 26), dtype=np.uint8)
    t = frame_idx * 0.06
    cx = int(width * 0.5 + np.sin(t) * 55)
    cy = int(height * 0.52 + np.cos(t * 0.7) * 24)
    for x in range(0, width, 48):
        cv2.line(frame, (x, 0), (x, height), (24, 31, 40), 1)
    for y in range(0, height, 48):
        cv2.line(frame, (0, y), (width, y), (24, 31, 40), 1)
    cv2.circle(frame, (cx, cy), 46, (44, 175, 130), 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 6, (52, 224, 161), -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        "SYNTHETIC FEED (NO WEBCAM ATTACHED)",
        (20, height - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (140, 165, 185),
        1,
        cv2.LINE_AA,
    )
    return frame


class SignVisionService:
    """Thread-safe real-time SignVision perception, translation, and streaming engine."""

    def __init__(self, config: Optional[SignVisionServiceConfig] = None) -> None:
        self.config = config or SignVisionServiceConfig()
        self.assets_dir = _resolve_assets_dir(self.config.assets_dir)

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._running = False
        self._loop_thread: Optional[threading.Thread] = None

        self._tracker: Optional[SignHandTracker] = None
        self._worker: Optional[AsyncTrackerWorker] = None
        self._cam: Optional[ThreadedCamera] = None
        self._classifier: Optional[BaseSignClassifier] = None
        self._decoder: Optional[TemporalSignDecoder] = None
        self._recognizer = IraqiSignRecognizer(
            confirm_frames=self.config.confirm_frames,
            hold_ms=self.config.hold_ms,
            prototypes_path=self.config.prototypes_path,
        )
        self._builder = SentenceBuilder(mode="word")
        self._speech = SpeechHook(enabled=self.config.enable_speech)

        # Runtime UI & stream toggles
        self.show_hands: bool = True
        self.show_face: bool = bool(self.config.enable_face_tracking)
        self.language: str = self.config.language if self.config.language in ("ar", "en", "both") else "ar"
        self.speak_enabled: bool = bool(self.config.enable_speech)

        # Teaching state
        self._teach_target: Optional[str] = None
        self._teach_deadline: float = 0.0
        self._status_banner: str = ""
        self._status_banner_until: float = 0.0

        # Live telemetry snapshots & MJPEG buffer
        self._latest_jpeg: Optional[bytes] = None
        self._jpeg_seq: int = 0
        self._event_seq: int = 0
        self._last_committed_sign: Optional[str] = None
        self._last_commit_wall: float = 0.0
        self._recent_events: List[Dict[str, Any]] = []

        self._state: Dict[str, Any] = self._build_initial_state()

    @property
    def is_running(self) -> bool:
        """Returns True while the background perception and streaming loop is active."""
        return self._running

    def _build_initial_state(self) -> Dict[str, Any]:
        return {
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            "running": False,
            "synthetic": self.config.synthetic,
            "engine_mode": "model" if self.config.model_dir else "iraqi_live",
            "backend": "none",
            "delegate": "none",
            "model_type": None,
            "camera_fps": 0.0,
            "pipeline_fps": 0.0,
            "inference_fps": 0.0,
            "latency_ms": 0.0,
            "hands": {"left": False, "right": False},
            "face": {"present": False, "closest_zone": "away", "nmm": [0.0] * 7},
            "active_sign": None,
            "active_name_ar": None,
            "active_name_en": None,
            "confidence": 0.0,
            "is_holding_last": False,
            "candidate_sign": None,
            "candidate_progress": 0.0,
            "top_candidates": [],
            "transcript_tokens": [],
            "transcript_ar": "",
            "transcript_en": "",
            "transcript": "",
            "controls": {
                "show_hands": self.show_hands,
                "show_face": self.show_face,
                "enhance_lighting": self.config.enhance_lighting,
                "speak_enabled": self.speak_enabled,
                "speech_available": self._speech.is_available,
                "speech_backend": self._speech.backend_name,
                "language": self.language,
            },
            "teach": {"target": None, "remaining_sec": 0.0, "banner": ""},
            "prototype_counts": self._recognizer.prototype_counts,
            "event_seq": 0,
            "timestamp_ms": 0.0,
        }

    def start(self) -> SignVisionService:
        """Starts tracker, optional classifier, camera (or synthetic fallback), and worker loop."""
        if self._running:
            return self

        self._tracker = SignHandTracker(
            max_num_hands=2,
            enable_smoothing=True,
            inference_width=self.config.inference_width,
            enhance_lighting=self.config.enhance_lighting,
            preferred_backend=self.config.preferred_backend,  # type: ignore[arg-type]
            delegate=self.config.delegate,  # type: ignore[arg-type]
            enable_face_tracking=self.config.enable_face_tracking,
            face_inference_width=256,
            face_cadence=max(1, int(self.config.face_cadence)),
            parallel_face_inference=True,
            non_blocking_face=True,
            enable_gestures=False,
        )

        if self.config.model_dir:
            self._classifier = load_sign_classifier(self.config.model_dir, provider=self.config.onnx_provider)
            self._classifier.validate_runtime_compatibility(
                self._tracker.active_backend_name,
                feature_dim=TOTAL_FEATURE_DIM,
                schema_version=SCHEMA_VERSION,
                allow_backend_mismatch=self.config.allow_backend_mismatch,
            )
            self._decoder = TemporalSignDecoder(min_confidence=0.68, min_hold_frames=5, release_frames=4)

        if not self.config.synthetic:
            try:
                self._cam = ThreadedCamera(
                    device_index=self.config.camera_id,
                    width=self.config.width,
                    height=self.config.height,
                    target_fps=self.config.target_fps,
                    mirror=True,
                    anti_blur_mode=self.config.anti_blur_mode,
                )
                self._cam.start()
            except Exception as exc:
                logger.warning("Camera %d unavailable (%s); falling back to synthetic feed.", self.config.camera_id, exc)
                self._cam = None
                self.config.synthetic = True

        self._worker = AsyncTrackerWorker(self._tracker, name="SignVisionServiceTracker")
        self._worker.start()

        if self.speak_enabled:
            self._speech.start()

        self._running = True
        with self._lock:
            self._state["running"] = True
            self._state["synthetic"] = self.config.synthetic
            self._state["backend"] = self._tracker.active_backend_name
            self._state["delegate"] = self._tracker.active_delegate
        self._loop_thread = threading.Thread(target=self._run_loop, name="SignVisionServiceLoop", daemon=True)
        self._loop_thread.start()
        return self

    def stop(self) -> None:
        """Stops streaming, camera, inference worker, and TTS thread cleanly."""
        self._running = False
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._loop_thread is not None and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=2.0)
        self._loop_thread = None

        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        if self._cam is not None:
            self._cam.stop()
            self._cam = None
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None
        self._speech.stop()

        with self._lock:
            self._state["running"] = False

    def get_catalog(self) -> List[Dict[str, Any]]:
        """Returns catalog metadata, image URLs, and personal template counts for all 12 signs."""
        proto_counts = self._recognizer.prototype_counts
        capture_root = Path(self.config.capture_dir)
        items: List[Dict[str, Any]] = []
        for spec in _LIVE_SPECS:
            img_file = self.assets_dir / f"{spec.label}.png"
            label_dir = capture_root / spec.label
            clip_count = sum(1 for _ in label_dir.glob("*.npz")) if label_dir.is_dir() else 0
            items.append(
                {
                    "label": spec.label,
                    "name_ar": spec.name_ar,
                    "name_en": spec.name_en,
                    "kind": spec.kind,
                    "min_hands": spec.min_hands,
                    "uses_face": spec.uses_face,
                    "hint_en": spec.hint_en,
                    "hint_ar": spec.hint_ar,
                    "image_url": f"/assets/signs/{spec.label}.png" if img_file.exists() else None,
                    "templates": proto_counts.get(spec.label, 0),
                    "recorded_clips": clip_count,
                }
            )
        return items

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def get_recent_events(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._recent_events[-limit:])

    def wait_for_jpeg(self, last_seq: int, timeout: float = 0.5) -> Tuple[Optional[bytes], int]:
        """Blocks until a newer JPEG frame is encoded for MJPEG streaming."""
        with self._frame_cond:
            if self._jpeg_seq <= last_seq and self._running:
                self._frame_cond.wait_for(lambda: self._jpeg_seq > last_seq or not self._running, timeout=timeout)
            return self._latest_jpeg, self._jpeg_seq

    def update_controls(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Applies live control updates from the dashboard or robot API."""
        with self._lock:
            if "show_hands" in payload:
                self.show_hands = bool(payload["show_hands"])
            if "show_face" in payload:
                self.show_face = bool(payload["show_face"])
            if "enhance_lighting" in payload and self._tracker is not None:
                self._tracker.enhance_lighting = bool(payload["enhance_lighting"])
            if "language" in payload and payload["language"] in ("ar", "en", "both"):
                self.language = str(payload["language"])
            if "speak_enabled" in payload:
                self.speak_enabled = bool(payload["speak_enabled"])
                self._speech.enabled = self.speak_enabled
                if self.speak_enabled:
                    self._speech.start()
            action = payload.get("action")
            if action == "clear_transcript":
                self._builder.clear()
                if self._decoder is not None:
                    self._decoder.reset()
                self._last_committed_sign = None
            elif action == "backspace":
                self._builder.backspace()
            elif action == "reset":
                self._recognizer.reset()
                if self._decoder is not None:
                    self._decoder.reset()
                if isinstance(self._classifier, SequenceSignClassifier):
                    self._classifier.reset()
                self._last_committed_sign = None
            elif action == "speak_now":
                txt = self._format_transcript(self.language)
                if txt:
                    self._speech.enabled = True
                    self._speech.speak(txt)
                    self._speech.enabled = self.speak_enabled
            self._sync_controls_locked()
            self._sync_transcript_locked()
            return dict(self._state)

    def start_teach(self, label: str, duration_sec: float = 1.3) -> Dict[str, Any]:
        """Arms a 1.3s personal-style prototype capture for a valid catalog `label`."""
        clean = label.strip().upper()
        if clean not in _LIVE_LABELS:
            raise ValueError(f"Unknown sign label '{label}'. Expected one of: {sorted(_LIVE_LABELS)}")
        with self._lock:
            self._teach_target = clean
            self._teach_deadline = time.perf_counter() + max(0.4, float(duration_sec))
            self._status_banner = f"Perform '{clean}' now..."
            self._status_banner_until = self._teach_deadline + 0.5
        return {"status": "armed", "label": clean, "duration_sec": duration_sec}

    def clear_templates(self, label: Optional[str] = None) -> Dict[str, Any]:
        """Clears personal templates for one sign or all signs."""
        clean = label.strip().upper() if label else None
        with self._lock:
            self._recognizer.clear_personal_prototypes(clean)
            self._state["prototype_counts"] = self._recognizer.prototype_counts
            self._status_banner = f"Cleared templates ({clean or 'ALL'})"
            self._status_banner_until = time.perf_counter() + 1.5
        return {"status": "cleared", "label": clean or "ALL", "prototype_counts": self._recognizer.prototype_counts}

    def _format_token(self, label: str, lang: str) -> str:
        spec = _SPEC_MAP.get(label)
        if spec is None:
            return label
        if lang == "ar":
            return spec.name_ar
        if lang == "en":
            return spec.name_en
        return f"{spec.name_ar} ({spec.name_en})"

    def _format_transcript(self, lang: str) -> str:
        return " ".join(self._format_token(tok, lang) for tok in self._builder.tokens)

    def _sync_controls_locked(self) -> None:
        self._state["controls"] = {
            "show_hands": self.show_hands,
            "show_face": self.show_face,
            "enhance_lighting": self._tracker.enhance_lighting if self._tracker is not None else self.config.enhance_lighting,
            "speak_enabled": self.speak_enabled,
            "speech_available": self._speech.is_available,
            "speech_backend": self._speech.backend_name,
            "language": self.language,
        }

    def _sync_transcript_locked(self) -> None:
        self._state["transcript_tokens"] = self._builder.tokens
        self._state["transcript_ar"] = self._format_transcript("ar")
        self._state["transcript_en"] = self._format_transcript("en")
        self._state["transcript"] = self._format_transcript(self.language)

    def _commit_token_locked(self, label: str, confidence: float, ts_ms: float) -> None:
        self._builder.append(label)
        self._last_committed_sign = label
        self._last_commit_wall = time.perf_counter()
        self._event_seq += 1
        spec = _SPEC_MAP.get(label)
        ev = {
            "event": "sign_committed",
            "event_seq": self._event_seq,
            "sign": label,
            "name_ar": spec.name_ar if spec else label,
            "name_en": spec.name_en if spec else label,
            "confidence": round(float(confidence), 4),
            "timestamp_ms": round(float(ts_ms), 2),
        }
        self._recent_events.append(ev)
        if len(self._recent_events) > 50:
            del self._recent_events[0]
        if self.speak_enabled:
            spoken = spec.name_ar if (spec and self.language in ("ar", "both")) else (spec.name_en if spec else label)
            self._speech.speak(spoken)

    def _run_loop(self) -> None:
        assert self._tracker is not None and self._worker is not None
        last_consumed_idx = -1
        last_processed_seq = 0
        frame_idx = 0
        fps_hist: List[float] = []
        last_t = time.perf_counter()
        last_live_state = LiveSignState(None, 0.0, None, 0.0, 0.0, False, {}, [])
        last_decoder_ev: Optional[DecoderEvent] = None

        while self._running:
            if self._cam is not None:
                ok, frame_bgr, new_idx, frame_ts = self._cam.read_new_frame(
                    last_consumed_index=last_consumed_idx, timeout=0.05
                )
                if not ok or frame_bgr is None:
                    continue
                last_consumed_idx = new_idx
                ts_ms = frame_ts * 1000.0
            else:
                frame_bgr = _make_synthetic_demo_frame(self.config.width, self.config.height, frame_idx)
                ts_ms = time.monotonic() * 1000.0
                time.sleep(1.0 / max(15, min(30, self.config.target_fps)))

            frame_idx += 1
            self._worker.submit(frame_bgr, ts_ms, copy=True)
            result, latest_seq, infer_fps = self._worker.get_latest()
            is_fresh = result is not None and latest_seq > last_processed_seq
            if is_fresh:
                last_processed_seq = latest_seq

            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            fps_hist.append(1.0 / dt if dt > 0 else 0.0)
            if len(fps_hist) > 45:
                fps_hist.pop(0)
            pipe_fps = sum(fps_hist) / len(fps_hist)

            # Render overlays and compress JPEG outside the state lock to keep HTTP/WS non-blocking
            draw_hands = self.show_hands
            draw_face = self.show_face
            if result is not None and (draw_hands or draw_face):
                canvas = self._tracker.draw_overlays(
                    frame_bgr,
                    result,
                    draw_hud=False,
                    draw_kinematics=False,
                    show_face=draw_face,
                    show_hands=draw_hands,
                    in_place=True,
                )
            else:
                canvas = frame_bgr

            ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)])
            jpeg_bytes: Optional[bytes] = buf.tobytes() if ok_enc else None

            with self._lock:
                # 1. Classification / recognition on fresh tracking outputs
                if result is not None and is_fresh:
                    if self._classifier is not None and self._decoder is not None:
                        pred = self._classifier.predict_frame(result.feature_vector)
                        last_decoder_ev = self._decoder.update(pred, timestamp_ms=result.timestamp_ms)
                        if last_decoder_ev.committed_token is not None:
                            self._commit_token_locked(
                                last_decoder_ev.committed_token,
                                last_decoder_ev.candidate_confidence,
                                result.timestamp_ms,
                            )
                    else:
                        last_live_state = self._recognizer.update(result)
                        act = last_live_state.active_sign
                        if act is not None and not last_live_state.is_holding_last:
                            if act != self._last_committed_sign or (now - self._last_commit_wall) >= 2.2:
                                self._commit_token_locked(act, last_live_state.confidence, result.timestamp_ms)
                        elif act is None:
                            self._last_committed_sign = None

                # 2. Personal teaching completion check
                teach_rem = 0.0
                if self._teach_target is not None:
                    teach_rem = max(0.0, self._teach_deadline - now)
                    if teach_rem <= 0.0:
                        tgt = self._teach_target
                        self._teach_target = None
                        ok_save = self._recognizer.register_personal_prototype(tgt)
                        self._status_banner = (
                            f"Saved personal template for {tgt}" if ok_save else f"No hand detected for {tgt}"
                        )
                        self._status_banner_until = now + 2.0

                # 3. Publish pre-encoded JPEG frame
                if jpeg_bytes is not None:
                    self._latest_jpeg = jpeg_bytes
                    self._jpeg_seq += 1
                    self._frame_cond.notify_all()

                # 4. Update JSON telemetry state
                active_sign: Optional[str] = None
                active_conf = 0.0
                cand_sign: Optional[str] = None
                cand_prog = 0.0
                holding_last = False
                top_cands: List[Dict[str, Any]] = []

                if self._classifier is not None and last_decoder_ev is not None:
                    active_sign = last_decoder_ev.committed_token or (
                        last_decoder_ev.candidate_label if last_decoder_ev.state in ("COMMITTED", "COOLDOWN") else None
                    )
                    active_conf = last_decoder_ev.candidate_confidence
                    cand_sign = last_decoder_ev.candidate_label
                    cand_prog = last_decoder_ev.candidate_progress
                    if cand_sign:
                        top_cands = [{"label": cand_sign, "confidence": round(active_conf, 3)}]
                else:
                    active_sign = last_live_state.active_sign
                    active_conf = last_live_state.confidence
                    cand_sign = last_live_state.candidate_sign
                    cand_prog = last_live_state.candidate_progress
                    holding_last = last_live_state.is_holding_last
                    top_cands = [
                        {
                            "label": lbl,
                            "name_ar": _SPEC_MAP[lbl].name_ar if lbl in _SPEC_MAP else lbl,
                            "confidence": round(float(sc), 3),
                        }
                        for lbl, sc in last_live_state.top_candidates
                    ]

                active_spec = _SPEC_MAP.get(active_sign) if active_sign else None
                rel_active = (result.right_face_relation or result.left_face_relation) if result is not None else None
                nmm = (
                    [round(float(v), 3) for v in result.face.non_manual_markers.tolist()]
                    if (result is not None and result.face is not None)
                    else [0.0] * 7
                )

                self._state.update(
                    {
                        "running": True,
                        "synthetic": self.config.synthetic,
                        "engine_mode": "model" if self._classifier is not None else "iraqi_live",
                        "backend": self._tracker.active_backend_name,
                        "delegate": self._tracker.active_delegate,
                        "model_type": self._classifier.metadata.get("model_type") if self._classifier else "iraqi_hybrid",
                        "camera_fps": round(self._cam.hardware_fps, 1) if self._cam is not None else 0.0,
                        "pipeline_fps": round(pipe_fps, 1),
                        "inference_fps": round(infer_fps, 1),
                        "latency_ms": round(result.inference_latency_ms, 2) if result is not None else 0.0,
                        "hands": {
                            "left": bool(result is not None and result.left_hand is not None),
                            "right": bool(result is not None and result.right_hand is not None),
                        },
                        "face": {
                            "present": bool(result is not None and result.face is not None),
                            "closest_zone": rel_active.closest_zone if rel_active is not None else "away",
                            "nmm": nmm,
                        },
                        "active_sign": active_sign,
                        "active_name_ar": active_spec.name_ar if active_spec else active_sign,
                        "active_name_en": active_spec.name_en if active_spec else active_sign,
                        "confidence": round(float(active_conf), 3),
                        "is_holding_last": holding_last,
                        "candidate_sign": cand_sign,
                        "candidate_progress": round(float(cand_prog), 3),
                        "top_candidates": top_cands,
                        "controls": {
                            "show_hands": self.show_hands,
                            "show_face": self.show_face,
                            "enhance_lighting": self._tracker.enhance_lighting,
                            "speak_enabled": self.speak_enabled,
                            "speech_available": self._speech.is_available,
                            "speech_backend": self._speech.backend_name,
                            "language": self.language,
                        },
                        "teach": {
                            "target": self._teach_target,
                            "remaining_sec": round(teach_rem, 2),
                            "banner": self._status_banner if now < self._status_banner_until else "",
                        },
                        "prototype_counts": self._recognizer.prototype_counts,
                        "event_seq": self._event_seq,
                        "timestamp_ms": round(ts_ms, 1),
                    }
                )
                self._sync_transcript_locked()
