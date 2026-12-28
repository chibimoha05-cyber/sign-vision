"""Pluggable sign classification interfaces, static sklearn models, and sequence hooks.

Provides the canonical `SignPrediction` output contract, schema and backend
distribution-shift validation, a production `StaticSignClassifier` built on
scikit-learn pipelines, and `SequenceBuffer` / `SequenceSignClassifier` adapters
ready for dynamic temporal models (1D-CNN / GRU / ONNX).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Literal, Optional, Sequence, Tuple, Union
import warnings
import numpy as np

from sign_vision.platform_utils import select_onnx_providers
from sign_vision.schema import SCHEMA_VERSION, TOTAL_FEATURE_DIM
from sign_vision.translation.catalog import IDLE_LABEL
from sign_vision.translation.dataset import REST_LABEL

logger = logging.getLogger(__name__)

_3D_BACKENDS = {"tasks", "solutions", "mediapipe"}
_2D_ZERO_Z_BACKENDS = {"rtmpose"}
_REST_LIKE_LABELS = {REST_LABEL, IDLE_LABEL}


@dataclass(slots=True)
class SignPrediction:
    """Canonical prediction result emitted by any static or sequence sign classifier."""

    label: str
    confidence: float
    top_k: List[Tuple[str, float]]
    is_rest: bool
    inference_latency_ms: float


class BaseSignClassifier(ABC):
    """Abstract interface shared by static and dynamic sign classifiers."""

    def __init__(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        self._metadata: Dict[str, Any] = dict(metadata or {})

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    @property
    def feature_dim(self) -> int:
        return int(self._metadata.get("feature_dim", TOTAL_FEATURE_DIM))

    @property
    def schema_version(self) -> str:
        return str(self._metadata.get("schema_version", SCHEMA_VERSION))

    @property
    def trained_backend(self) -> str:
        return str(self._metadata.get("trained_backend", "unknown"))

    @property
    def labels(self) -> List[str]:
        return list(self._metadata.get("labels", []))

    def validate_runtime_compatibility(
        self,
        active_backend: str,
        *,
        feature_dim: int = TOTAL_FEATURE_DIM,
        schema_version: str = SCHEMA_VERSION,
        allow_backend_mismatch: bool = False,
    ) -> None:
        """Validates feature contract compatibility and guards against 3D vs 2D Z=0 shift."""
        if int(feature_dim) != self.feature_dim:
            raise ValueError(
                f"Feature dimension mismatch: model expects {self.feature_dim}, "
                f"runtime produces {feature_dim}."
            )
        if str(schema_version) != self.schema_version:
            raise ValueError(
                f"Schema version mismatch: model expects '{self.schema_version}', "
                f"runtime produces '{schema_version}'."
            )

        trained = self.trained_backend.lower()
        active = active_backend.lower()
        if trained in ("unknown", "", "any") or trained == active:
            return

        if (trained in _3D_BACKENDS and active in _2D_ZERO_Z_BACKENDS) or (
            trained in _2D_ZERO_Z_BACKENDS and active in _3D_BACKENDS
        ):
            msg = (
                f"Backend distribution shift detected: model was trained on '{self.trained_backend}' "
                f"features, but tracker is running '{active_backend}'. MediaPipe emits 3D depth (Z!=0) "
                f"whereas RTMPose emits 2D keypoints with Z=0, which degrades classification accuracy."
            )
        else:
            msg = (
                f"Backend mismatch detected: model was trained on '{self.trained_backend}', "
                f"but tracker is running '{active_backend}'."
            )

        warnings.warn(msg, UserWarning, stacklevel=2)
        logger.warning(msg)
        if not allow_backend_mismatch:
            raise ValueError(f"{msg} Pass allow_backend_mismatch=True to override.")

    @abstractmethod
    def predict_frame(self, feature_vector: np.ndarray) -> SignPrediction:
        """Predicts a sign from a single canonical feature vector."""

    @abstractmethod
    def save(self, output_dir: Union[str, Path]) -> Path:
        """Saves model artifacts and metadata bundle to `output_dir`."""

    @classmethod
    @abstractmethod
    def load(cls, model_dir: Union[str, Path]) -> BaseSignClassifier:
        """Loads a persisted classifier bundle from `model_dir`."""


def _build_sklearn_pipeline(
    estimator_name: Literal["mlp", "rf"],
    n_train_samples: int,
    n_classes: int,
    random_state: int = 42,
) -> Any:
    """Constructs a standardized scikit-learn classification pipeline."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if estimator_name == "mlp":
        use_early_stopping = n_train_samples >= max(40, 12 * n_classes)
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=400,
            early_stopping=use_early_stopping,
            random_state=random_state,
        )
    elif estimator_name == "rf":
        clf = RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=1,
        )
    else:
        raise ValueError(f"Unsupported static model type: '{estimator_name}'. Choose 'auto', 'mlp', or 'rf'.")

    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


class StaticSignClassifier(BaseSignClassifier):
    """Production static sign classifier backed by a scikit-learn Pipeline."""

    def __init__(
        self,
        pipeline: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        top_k: int = 3,
    ) -> None:
        super().__init__(metadata=metadata)
        self._pipeline = pipeline
        self.top_k = int(top_k)

    @property
    def is_fitted(self) -> bool:
        return self._pipeline is not None

    def fit(
        self,
        X: np.ndarray,
        y: Sequence[str],
        *,
        model_type: Literal["auto", "mlp", "rf"] = "auto",
        trained_backend: str = "tasks",
        schema_version: str = SCHEMA_VERSION,
        test_size: float = 0.2,
        random_state: int = 42,
        groups: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """Validates, selects, evaluates, and fits the static classifier pipeline.

        When `groups` (e.g., recording session or signer IDs) has >= 2 distinct groups,
        uses leak-free `StratifiedGroupKFold` for validation and model selection instead
        of random frame splitting.
        """
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
        from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score, train_test_split

        features = np.asarray(X, dtype=np.float32)
        labels_arr = np.asarray(y, dtype=str)

        if features.ndim != 2 or features.shape[1] != TOTAL_FEATURE_DIM:
            raise ValueError(f"Expected X shape (N, {TOTAL_FEATURE_DIM}), got {features.shape}")
        if features.shape[0] != labels_arr.shape[0]:
            raise ValueError(f"Mismatched sample counts: X={features.shape[0]}, y={labels_arr.shape[0]}")
        if not np.all(np.isfinite(features)):
            raise ValueError("Training features contain NaN or Inf values.")

        unique_labels, counts = np.unique(labels_arr, return_counts=True)
        n_classes = len(unique_labels)
        if n_classes < 2:
            raise ValueError(
                f"Training requires at least 2 distinct sign classes, found {n_classes} ({unique_labels.tolist()})."
            )

        min_class_count = int(np.min(counts))
        if min_class_count < 2:
            sparse = {str(lbl): int(cnt) for lbl, cnt in zip(unique_labels, counts) if cnt < 2}
            raise ValueError(
                f"Every class requires at least 2 samples for stratified evaluation. Under-represented classes: {sparse}"
            )

        n_samples = features.shape[0]
        groups_arr: Optional[np.ndarray] = None
        use_group_split = False
        if groups is not None:
            groups_arr = np.asarray(groups, dtype=str)
            if groups_arr.shape[0] != n_samples:
                raise ValueError(f"Mismatched groups length: {groups_arr.shape[0]} vs {n_samples}")
            if len(np.unique(groups_arr)) >= 2:
                use_group_split = True

        evaluation_strategy = "stratified_random"
        if use_group_split and groups_arr is not None:
            n_unique_groups = len(np.unique(groups_arr))
            n_split_folds = max(2, min(5, n_unique_groups, int(round(1.0 / max(test_size, 0.1)))))
            sgkf = StratifiedGroupKFold(n_splits=n_split_folds, shuffle=True, random_state=random_state)
            train_idx, val_idx = next(sgkf.split(features, labels_arr, groups_arr))
            X_train, X_val = features[train_idx], features[val_idx]
            y_train, y_val = labels_arr[train_idx], labels_arr[val_idx]
            g_train = groups_arr[train_idx]
            evaluation_strategy = "stratified_group"
        else:
            effective_test_count = max(n_classes, int(round(n_samples * test_size)))
            if n_samples - effective_test_count < n_classes:
                effective_test_count = n_classes
            effective_test_size = effective_test_count / n_samples

            X_train, X_val, y_train, y_val = train_test_split(
                features,
                labels_arr,
                test_size=effective_test_size,
                stratify=labels_arr,
                random_state=random_state,
            )
            g_train = None

        train_counts = np.unique(y_train, return_counts=True)[1]
        min_train_count = int(np.min(train_counts))
        candidate_scores: Dict[str, float] = {}

        if model_type == "auto":
            for cand in ("mlp", "rf"):
                pipe = _build_sklearn_pipeline(cand, len(y_train), n_classes, random_state=random_state)
                if g_train is not None and len(np.unique(g_train)) >= 3:
                    n_splits = min(5, len(np.unique(g_train)))
                    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                    scores = cross_val_score(pipe, X_train, y_train, groups=g_train, cv=cv, scoring="f1_macro")
                    candidate_scores[cand] = float(np.mean(scores))
                elif min_train_count >= 3:
                    n_splits = min(5, min_train_count)
                    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
                    candidate_scores[cand] = float(np.mean(scores))
                else:
                    pipe.fit(X_train, y_train)
                    preds = pipe.predict(X_val)
                    candidate_scores[cand] = float(f1_score(y_val, preds, average="macro", zero_division=0))

            selected_type: Literal["mlp", "rf"] = (
                "mlp" if candidate_scores["mlp"] >= candidate_scores["rf"] else "rf"
            )
        else:
            selected_type = model_type

        eval_pipe = _build_sklearn_pipeline(selected_type, len(y_train), n_classes, random_state=random_state)
        eval_pipe.fit(X_train, y_train)
        val_preds = eval_pipe.predict(X_val)

        val_accuracy = float(accuracy_score(y_val, val_preds))
        val_macro_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        sorted_labels = [str(lbl) for lbl in sorted(unique_labels.tolist())]
        cm = confusion_matrix(y_val, val_preds, labels=sorted_labels)
        report_text = classification_report(y_val, val_preds, labels=sorted_labels, zero_division=0)

        final_pipe = _build_sklearn_pipeline(selected_type, n_samples, n_classes, random_state=random_state)
        final_pipe.fit(features, labels_arr)
        self._pipeline = final_pipe

        self._metadata = {
            "model_type": selected_type,
            "requested_model_type": model_type,
            "evaluation_strategy": evaluation_strategy,
            "schema_version": schema_version,
            "feature_dim": TOTAL_FEATURE_DIM,
            "trained_backend": trained_backend,
            "labels": sorted_labels,
            "num_samples": int(n_samples),
            "val_samples": int(len(y_val)),
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
            "candidate_cv_macro_f1": candidate_scores,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        return {
            "selected_model_type": selected_type,
            "evaluation_strategy": evaluation_strategy,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
            "candidate_cv_macro_f1": candidate_scores,
            "labels": sorted_labels,
            "confusion_matrix": cm.tolist(),
            "classification_report": report_text,
            "metadata": self.metadata,
        }

    def predict_frame(self, feature_vector: np.ndarray, top_k: Optional[int] = None) -> SignPrediction:
        """Predicts a sign from a 182-D feature vector with a zero-hand fast-path."""
        if self._pipeline is None:
            raise RuntimeError("StaticSignClassifier is not fitted. Call fit() or load() first.")

        vec = np.asarray(feature_vector, dtype=np.float32)
        if vec.shape != (self.feature_dim,):
            raise ValueError(f"Expected feature vector shape ({self.feature_dim},), got {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError("Feature vector contains NaN or Inf values.")

        if float(vec[0]) == 0.0 and float(vec[1]) == 0.0:
            return SignPrediction(
                label=REST_LABEL,
                confidence=1.0,
                top_k=[],
                is_rest=True,
                inference_latency_ms=0.0,
            )

        t0 = time.perf_counter()
        probs = self._pipeline.predict_proba(vec.reshape(1, -1))[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        classes = [str(c) for c in self._pipeline.classes_]
        k = self.top_k if top_k is None else int(top_k)
        order = np.argsort(probs)[::-1]
        top_entries = [(classes[int(i)], float(probs[int(i)])) for i in order[: max(1, k)]]

        best_label, best_conf = top_entries[0]
        return SignPrediction(
            label=best_label,
            confidence=best_conf,
            top_k=top_entries,
            is_rest=(best_label in _REST_LIKE_LABELS),
            inference_latency_ms=float(latency_ms),
        )

    def save(self, output_dir: Union[str, Path]) -> Path:
        """Saves `model.joblib` and `metadata.json` into `output_dir`."""
        import joblib

        if self._pipeline is None:
            raise RuntimeError("Cannot save an unfitted StaticSignClassifier.")

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        joblib.dump(self._pipeline, out_path / "model.joblib")
        with open(out_path / "metadata.json", mode="w", encoding="utf-8") as mf:
            json.dump(self._metadata, mf, indent=2, ensure_ascii=False)

        return out_path

    @classmethod
    def load(cls, model_dir: Union[str, Path]) -> StaticSignClassifier:
        """Loads `model.joblib` and `metadata.json` from `model_dir`."""
        import joblib

        bundle_dir = Path(model_dir)
        model_file = bundle_dir / "model.joblib"
        meta_file = bundle_dir / "metadata.json"

        if not model_file.exists():
            raise FileNotFoundError(f"Classifier weights not found: {model_file}")
        if not meta_file.exists():
            raise FileNotFoundError(f"Classifier metadata not found: {meta_file}")

        with open(meta_file, mode="r", encoding="utf-8") as mf:
            metadata = json.load(mf)

        for required in ("model_type", "schema_version", "feature_dim", "trained_backend", "labels"):
            if required not in metadata:
                raise ValueError(f"Classifier metadata missing required key '{required}': {meta_file}")

        pipeline = joblib.load(model_file)
        if hasattr(pipeline, "named_steps") and "clf" in pipeline.named_steps:
            clf_step = pipeline.named_steps["clf"]
            if hasattr(clf_step, "n_jobs"):
                clf_step.n_jobs = 1
        return cls(pipeline=pipeline, metadata=metadata)


class SequenceBuffer:
    """Fixed-length rolling temporal window buffer `(T, F)` for dynamic sign models."""

    def __init__(self, seq_len: int = 30, feature_dim: int = TOTAL_FEATURE_DIM) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        self.seq_len = int(seq_len)
        self.feature_dim = int(feature_dim)
        self._frames: Deque[np.ndarray] = deque(maxlen=self.seq_len)

    def push(self, feature_vector: np.ndarray) -> None:
        """Appends one validated feature vector to the rolling window."""
        vec = np.asarray(feature_vector, dtype=np.float32)
        if vec.shape != (self.feature_dim,):
            raise ValueError(f"Expected feature vector shape ({self.feature_dim},), got {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError("Feature vector contains NaN or Inf values.")
        self._frames.append(vec.copy())

    @property
    def is_ready(self) -> bool:
        """True once `seq_len` frames have been accumulated."""
        return len(self._frames) == self.seq_len

    def as_array(self, pad: bool = False) -> np.ndarray:
        """Returns a `(T, F)` float32 array representing the buffered window."""
        if not self.is_ready:
            if not pad:
                raise ValueError(f"SequenceBuffer has {len(self._frames)}/{self.seq_len} frames.")
            out = np.zeros((self.seq_len, self.feature_dim), dtype=np.float32)
            if self._frames:
                stacked = np.stack(list(self._frames), axis=0)
                out[-len(self._frames) :] = stacked
            return out
        return np.stack(list(self._frames), axis=0).astype(np.float32, copy=False)

    def clear(self) -> None:
        """Clears all buffered frames."""
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)


class SequenceSignClassifier(BaseSignClassifier):
    """Adapter for dynamic sequence models (1D-CNN / GRU / Transformer via ONNX)."""

    def __init__(
        self,
        seq_len: int = 30,
        onnx_session: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        top_k: int = 3,
    ) -> None:
        meta = dict(metadata or {})
        meta.setdefault("seq_len", int(seq_len))
        meta.setdefault("feature_dim", TOTAL_FEATURE_DIM)
        meta.setdefault("schema_version", SCHEMA_VERSION)
        super().__init__(metadata=meta)
        self.seq_len = int(meta["seq_len"])
        self.top_k = int(top_k)
        self._session = onnx_session
        self.buffer = SequenceBuffer(seq_len=self.seq_len, feature_dim=self.feature_dim)

    def reset(self) -> None:
        """Clears the internal sequence window."""
        self.buffer.clear()

    @property
    def active_providers(self) -> List[str]:
        if self._session is None:
            return []
        try:
            return list(self._session.get_providers())
        except Exception:
            return []

    def predict_clip(
        self,
        raw_frames: np.ndarray,
        raw_timestamps_ms: Optional[np.ndarray] = None,
        *,
        max_gap_repair: int = 3,
    ) -> SignPrediction:
        """Repairs short dropouts, resamples a variable-length clip to `seq_len`, and predicts."""
        from sign_vision.translation.spotter import interpolate_short_gaps, resample_sequence

        repaired, _ = interpolate_short_gaps(raw_frames, max_gap=max_gap_repair)
        resampled, _ = resample_sequence(repaired, target_len=self.seq_len, timestamps_ms=raw_timestamps_ms)
        return self.predict_sequence(resampled)

    def predict_sequence(self, sequence: np.ndarray) -> SignPrediction:
        """Runs inference over a `(T, F)` temporal sequence tensor."""
        seq = np.asarray(sequence, dtype=np.float32)
        if seq.shape != (self.seq_len, self.feature_dim):
            raise ValueError(f"Expected sequence shape ({self.seq_len}, {self.feature_dim}), got {seq.shape}")

        if self._session is None:
            raise NotImplementedError(
                "No ONNX temporal model session is attached. Load an exported ONNX bundle or subclass predict_sequence()."
            )

        t0 = time.perf_counter()
        input_name = self._session.get_inputs()[0].name
        raw_out = self._session.run(None, {input_name: seq[np.newaxis, :, :]})[0][0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        logits = np.asarray(raw_out, dtype=np.float64)
        if self._metadata.get("output_type") == "probabilities":
            probs = np.clip(logits, 0.0, 1.0)
            s = float(np.sum(probs))
            probs = probs / s if s > 0 else np.full_like(probs, 1.0 / max(1, len(probs)))
        else:
            shifted = logits - np.max(logits)
            exp_vals = np.exp(shifted)
            probs = exp_vals / np.sum(exp_vals)

        labels = self.labels
        if len(labels) != len(probs):
            labels = [str(i) for i in range(len(probs))]

        order = np.argsort(probs)[::-1]
        top_entries = [(labels[int(i)], float(probs[int(i)])) for i in order[: max(1, self.top_k)]]
        best_label, best_conf = top_entries[0]

        return SignPrediction(
            label=best_label,
            confidence=best_conf,
            top_k=top_entries,
            is_rest=(best_label in _REST_LIKE_LABELS),
            inference_latency_ms=float(latency_ms),
        )

    def predict_frame(self, feature_vector: np.ndarray) -> SignPrediction:
        """Buffers incoming frames and triggers sequence inference once `seq_len` frames accumulate."""
        vec = np.asarray(feature_vector, dtype=np.float32)
        if vec.shape != (self.feature_dim,):
            raise ValueError(f"Expected feature vector shape ({self.feature_dim},), got {vec.shape}")

        if float(vec[0]) == 0.0 and float(vec[1]) == 0.0:
            self.buffer.clear()
            return SignPrediction(
                label=REST_LABEL,
                confidence=1.0,
                top_k=[],
                is_rest=True,
                inference_latency_ms=0.0,
            )

        self.buffer.push(vec)
        if not self.buffer.is_ready:
            return SignPrediction(
                label=REST_LABEL,
                confidence=1.0,
                top_k=[],
                is_rest=True,
                inference_latency_ms=0.0,
            )

        return self.predict_sequence(self.buffer.as_array())

    def save(self, output_dir: Union[str, Path]) -> Path:
        """Saves sequence classifier metadata to `output_dir`."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "metadata.json", mode="w", encoding="utf-8") as mf:
            json.dump(self._metadata, mf, indent=2, ensure_ascii=False)
        return out_path

    @classmethod
    def load(
        cls,
        model_dir: Union[str, Path],
        *,
        provider: str = "auto",
    ) -> SequenceSignClassifier:
        """Loads an ONNX temporal sign classifier bundle (`model.onnx` + `metadata.json`)."""
        import onnxruntime as ort

        bundle_dir = Path(model_dir)
        onnx_file = bundle_dir / "model.onnx"
        meta_file = bundle_dir / "metadata.json"

        if not meta_file.exists():
            raise FileNotFoundError(f"Sequence classifier metadata not found: {meta_file}")
        if not onnx_file.exists():
            raise FileNotFoundError(f"ONNX sequence model not found: {onnx_file}")

        with open(meta_file, mode="r", encoding="utf-8") as mf:
            metadata = json.load(mf)

        providers = select_onnx_providers(provider)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(onnx_file), sess_options=sess_opts, providers=providers)
        return cls(seq_len=int(metadata.get("seq_len", 30)), onnx_session=session, metadata=metadata)


def load_sign_classifier(
    model_dir: Union[str, Path],
    *,
    provider: str = "auto",
) -> BaseSignClassifier:
    """Auto-detects and loads either a dynamic ONNX `SequenceSignClassifier` or static `StaticSignClassifier`."""
    bundle_dir = Path(model_dir)
    if (bundle_dir / "model.onnx").exists():
        return SequenceSignClassifier.load(bundle_dir, provider=provider)
    if (bundle_dir / "model.joblib").exists():
        return StaticSignClassifier.load(bundle_dir)
    raise FileNotFoundError(
        f"No model.onnx or model.joblib found in classifier directory: {bundle_dir}"
    )
