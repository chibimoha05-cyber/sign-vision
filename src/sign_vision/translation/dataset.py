"""Unified static CSV and dynamic sequence (.npz) dataset I/O for sign translation.

Supports the frozen v4_182 symmetric two-hand + face feature vector contract, strict
schema and finite-value validation, reserved background/rest class handling,
and UTF-8 / Arabic label persistence across macOS, Linux, and Windows filesystems.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from sign_vision.schema import SCHEMA_VERSION, TOTAL_FEATURE_DIM

REST_LABEL = "_REST_"
STATIC_META_COLUMNS = (
    "timestamp_ms",
    "label",
    "backend",
    "schema_version",
    "has_left",
    "has_right",
)

_UNSAFE_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def build_static_csv_header(feature_dim: int = TOTAL_FEATURE_DIM) -> List[str]:
    """Returns canonical CSV header for static single-frame sign samples."""
    if feature_dim < 2:
        raise ValueError(f"feature_dim must be >= 2, got {feature_dim}")
    payload_dim = feature_dim - 2
    return list(STATIC_META_COLUMNS) + [f"f_{i}" for i in range(payload_dim)]


def _sanitize_label_dir(label: str) -> str:
    """Maps an arbitrary UTF-8 label (including Arabic) to a safe directory name."""
    cleaned = _UNSAFE_PATH_CHARS.sub("_", label.strip()).strip(". ")
    if not cleaned:
        digest = hashlib.sha1(label.encode("utf-8")).hexdigest()[:10]
        return f"label_{digest}"
    return cleaned


def _manifest_path_for(csv_path: Path) -> Path:
    return csv_path.with_suffix(".manifest.json")


class StaticDatasetStore:
    """Append-safe CSV store with JSON manifest sidecar for static sign samples."""

    def __init__(
        self,
        csv_path: Union[str, Path],
        schema_version: str = SCHEMA_VERSION,
        feature_dim: int = TOTAL_FEATURE_DIM,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.manifest_path = _manifest_path_for(self.csv_path)
        self.schema_version = schema_version
        self.feature_dim = int(feature_dim)
        self._header = build_static_csv_header(self.feature_dim)
        self._file: Any = None
        self._writer: Any = None

    def open(self) -> StaticDatasetStore:
        """Opens the CSV file for appending and validates or writes the header."""
        if self._file is not None:
            return self

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0

        if file_exists:
            with open(self.csv_path, mode="r", newline="", encoding="utf-8") as rf:
                reader = csv.reader(rf)
                existing_header = next(reader, None)
            if existing_header != self._header:
                raise ValueError(
                    f"Existing CSV header mismatch in {self.csv_path}: "
                    f"expected {len(self._header)} columns ({self.schema_version}), "
                    f"found {len(existing_header or [])} columns."
                )

        self._file = open(self.csv_path, mode="a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)

        if not file_exists:
            self._writer.writerow(self._header)
            self._file.flush()

        return self

    def close(self) -> None:
        """Flushes and closes the underlying CSV file handle and updates manifest."""
        if self._file is not None:
            try:
                self._file.flush()
            finally:
                self._file.close()
                self._file = None
                self._writer = None
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            self.write_manifest()

    def __enter__(self) -> StaticDatasetStore:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def append_sample(
        self,
        label: str,
        feature_vector: np.ndarray,
        timestamp_ms: float,
        backend: str = "tasks",
        allow_no_hand: bool = False,
        flush: bool = True,
    ) -> bool:
        """Appends a single validated feature vector row to the static dataset."""
        vec = np.asarray(feature_vector, dtype=np.float32)
        if vec.shape != (self.feature_dim,):
            raise ValueError(f"Expected feature vector of shape ({self.feature_dim},), got {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError("Feature vector contains NaN or Inf values.")

        has_left = int(round(float(vec[0])))
        has_right = int(round(float(vec[1])))
        if not allow_no_hand and label != REST_LABEL and has_left == 0 and has_right == 0:
            return False

        opened_locally = self._file is None
        if opened_locally:
            self.open()

        try:
            row = [
                int(round(float(timestamp_ms))),
                str(label),
                str(backend),
                self.schema_version,
                has_left,
                has_right,
            ] + [float(v) for v in vec[2:]]
            self._writer.writerow(row)
            if flush:
                self._file.flush()
        finally:
            if opened_locally:
                self.close()

        return True

    def save_samples(
        self,
        X: np.ndarray,
        y: Sequence[str],
        backend: str = "tasks",
        timestamps_ms: Optional[Sequence[float]] = None,
        allow_no_hand: bool = True,
    ) -> Path:
        """Writes a batch of feature vectors `(N, F)` and labels `(N,)` to CSV."""
        features = np.asarray(X, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(f"Expected X shape (N, {self.feature_dim}), got {features.shape}")
        if len(y) != features.shape[0]:
            raise ValueError(f"Sample count mismatch: X has {features.shape[0]} rows, y has {len(y)}")
        if not np.all(np.isfinite(features)):
            raise ValueError("Feature matrix X contains NaN or Inf values.")

        with self:
            for idx in range(features.shape[0]):
                ts = float(timestamps_ms[idx]) if timestamps_ms is not None else float((idx + 1) * 33)
                self.append_sample(
                    label=str(y[idx]),
                    feature_vector=features[idx],
                    timestamp_ms=ts,
                    backend=backend,
                    allow_no_hand=allow_no_hand,
                    flush=False,
                )
            if self._file is not None:
                self._file.flush()

        return self.csv_path

    def write_manifest(self) -> Path:
        """Writes a JSON sidecar manifest summarizing the CSV dataset contents."""
        _, _, metadata = load_static_dataset(
            self.csv_path,
            expected_feature_dim=self.feature_dim,
            expected_schema=self.schema_version,
            allow_empty=True,
        )
        metadata["csv_file"] = self.csv_path.name
        metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(self.manifest_path, mode="w", encoding="utf-8") as mf:
            json.dump(metadata, mf, indent=2, ensure_ascii=False)
        return self.manifest_path


def load_static_dataset(
    path: Union[str, Path],
    expected_feature_dim: int = TOTAL_FEATURE_DIM,
    expected_schema: str = SCHEMA_VERSION,
    allow_empty: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Loads and validates a static CSV sign dataset.

    Returns:
        Tuple of `(X, y, metadata)` where `X` has shape `(N, expected_feature_dim)`
        and dtype `float32`, `y` has shape `(N,)` of UTF-8 strings, and `metadata`
        contains schema, backend, and per-class distribution summaries.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Static dataset CSV not found: {csv_path}")

    expected_header = build_static_csv_header(expected_feature_dim)

    rows_x: List[List[float]] = []
    rows_y: List[str] = []
    label_counts: Dict[str, int] = {}
    backend_counts: Dict[str, int] = {}

    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Dataset CSV is empty: {csv_path}")
        if header != expected_header:
            raise ValueError(
                f"Invalid CSV header in {csv_path}: expected {len(expected_header)} columns "
                f"for schema '{expected_schema}', got {len(header)} columns."
            )

        for line_num, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(expected_header):
                raise ValueError(
                    f"Malformed row {line_num} in {csv_path}: expected {len(expected_header)} fields, got {len(row)}"
                )

            label = row[1]
            backend = row[2]
            row_schema = row[3]
            if row_schema != expected_schema:
                raise ValueError(
                    f"Schema mismatch on row {line_num} in {csv_path}: "
                    f"expected '{expected_schema}', got '{row_schema}'"
                )

            try:
                has_left = float(row[4])
                has_right = float(row[5])
                payload = [float(v) for v in row[6:]]
            except ValueError as exc:
                raise ValueError(f"Non-numeric feature value on row {line_num} in {csv_path}") from exc

            vec = [has_left, has_right] + payload
            rows_x.append(vec)
            rows_y.append(label)
            label_counts[label] = label_counts.get(label, 0) + 1
            backend_counts[backend] = backend_counts.get(backend, 0) + 1

    if not rows_x:
        if allow_empty:
            empty_x = np.empty((0, expected_feature_dim), dtype=np.float32)
            empty_y = np.empty((0,), dtype=object)
            return empty_x, empty_y, {
                "schema_version": expected_schema,
                "feature_dim": expected_feature_dim,
                "total_samples": 0,
                "label_counts": {},
                "backends": {},
                "primary_backend": "unknown",
            }
        raise ValueError(f"Dataset CSV contains zero samples: {csv_path}")

    X = np.asarray(rows_x, dtype=np.float32)
    y = np.asarray(rows_y, dtype=str)

    if X.shape != (len(rows_y), expected_feature_dim):
        raise ValueError(f"Unexpected feature matrix shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Dataset {csv_path} contains NaN or Inf values.")

    primary_backend = max(backend_counts.items(), key=lambda kv: kv[1])[0] if backend_counts else "unknown"
    metadata: Dict[str, Any] = {
        "schema_version": expected_schema,
        "feature_dim": expected_feature_dim,
        "total_samples": int(X.shape[0]),
        "num_classes": len(label_counts),
        "labels": sorted(label_counts.keys()),
        "label_counts": dict(sorted(label_counts.items())),
        "backends": dict(sorted(backend_counts.items())),
        "primary_backend": primary_backend,
    }
    return X, y, metadata


class SequenceDatasetStore:
    """Compressed `.npz` temporal clip store for dynamic sign language sequences."""

    def __init__(
        self,
        root_dir: Union[str, Path],
        schema_version: str = SCHEMA_VERSION,
        feature_dim: int = TOTAL_FEATURE_DIM,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.schema_version = schema_version
        self.feature_dim = int(feature_dim)

    def save_clip(
        self,
        label: str,
        frames: np.ndarray,
        timestamps_ms: np.ndarray,
        backend: str = "tasks",
        recorded_fps: float = 30.0,
        clip_id: Optional[str] = None,
        raw_frames: Optional[np.ndarray] = None,
        raw_timestamps_ms: Optional[np.ndarray] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persists a fixed-length temporal clip `(T, F)` (plus optional raw variable-length frames) to `.npz`."""
        arr = np.asarray(frames, dtype=np.float32)
        ts = np.asarray(timestamps_ms, dtype=np.float64)

        if arr.ndim != 2 or arr.shape[1] != self.feature_dim:
            raise ValueError(f"Expected frames shape (T, {self.feature_dim}), got {arr.shape}")
        if arr.shape[0] == 0:
            raise ValueError("Cannot save an empty sequence clip.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Sequence clip contains NaN or Inf values.")
        if ts.ndim != 1 or ts.shape[0] != arr.shape[0]:
            raise ValueError(f"timestamps_ms length {ts.shape} must match frame count {arr.shape[0]}")

        arrays_to_save: Dict[str, Any] = {
            "frames": arr,
            "timestamps_ms": ts,
        }

        meta: Dict[str, Any] = {
            "label": str(label),
            "schema_version": self.schema_version,
            "feature_dim": self.feature_dim,
            "backend": str(backend),
            "seq_len": int(arr.shape[0]),
            "recorded_fps": float(recorded_fps),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if raw_frames is not None:
            raw_arr = np.asarray(raw_frames, dtype=np.float32)
            if raw_arr.ndim != 2 or raw_arr.shape[1] != self.feature_dim:
                raise ValueError(f"Expected raw_frames shape (T_raw, {self.feature_dim}), got {raw_arr.shape}")
            if raw_arr.shape[0] == 0:
                raise ValueError("Cannot save empty raw_frames.")
            if not np.all(np.isfinite(raw_arr)):
                raise ValueError("raw_frames contains NaN or Inf values.")
            arrays_to_save["raw_frames"] = raw_arr
            meta["raw_seq_len"] = int(raw_arr.shape[0])
            if raw_timestamps_ms is not None:
                raw_ts = np.asarray(raw_timestamps_ms, dtype=np.float64)
                if raw_ts.ndim != 1 or raw_ts.shape[0] != raw_arr.shape[0]:
                    raise ValueError(
                        f"raw_timestamps_ms length {raw_ts.shape} must match raw_frames count {raw_arr.shape[0]}"
                    )
                arrays_to_save["raw_timestamps_ms"] = raw_ts
                if raw_ts.shape[0] >= 2:
                    meta["duration_ms"] = float(max(0.0, raw_ts[-1] - raw_ts[0]))

        if extra_metadata:
            for k, v in extra_metadata.items():
                if k not in ("label", "schema_version", "feature_dim", "seq_len"):
                    meta[k] = v

        label_dir = self.root_dir / _sanitize_label_dir(label)
        label_dir.mkdir(parents=True, exist_ok=True)

        if clip_id is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            clip_id = f"clip_{stamp}"

        clip_path = label_dir / f"{clip_id}.npz"
        arrays_to_save["metadata_json"] = np.array(json.dumps(meta, ensure_ascii=False))

        np.savez_compressed(clip_path, **arrays_to_save)
        return clip_path

    def count_clips(self, label: str) -> int:
        """Returns the number of saved `.npz` clips for `label` under `root_dir`."""
        label_dir = self.root_dir / _sanitize_label_dir(label)
        if not label_dir.exists():
            return 0
        return sum(1 for _ in label_dir.glob("*.npz"))


def save_sequence_clip(
    output_dir: Union[str, Path],
    label: str,
    frames: np.ndarray,
    timestamps_ms: np.ndarray,
    backend: str = "tasks",
    recorded_fps: float = 30.0,
    clip_id: Optional[str] = None,
    schema_version: str = SCHEMA_VERSION,
    feature_dim: int = TOTAL_FEATURE_DIM,
    raw_frames: Optional[np.ndarray] = None,
    raw_timestamps_ms: Optional[np.ndarray] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Convenience function to save one dynamic sign sequence clip `.npz`."""
    store = SequenceDatasetStore(output_dir, schema_version=schema_version, feature_dim=feature_dim)
    return store.save_clip(
        label=label,
        frames=frames,
        timestamps_ms=timestamps_ms,
        backend=backend,
        recorded_fps=recorded_fps,
        clip_id=clip_id,
        raw_frames=raw_frames,
        raw_timestamps_ms=raw_timestamps_ms,
        extra_metadata=extra_metadata,
    )


def load_sequence_dataset(
    directory: Union[str, Path],
    expected_seq_len: Optional[int] = None,
    expected_feature_dim: int = TOTAL_FEATURE_DIM,
    expected_schema: str = SCHEMA_VERSION,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Loads all `.npz` temporal clips under `directory` into `(X[N, T, F], y[N], metadata)`."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Sequence dataset directory not found: {root}")

    clip_files = sorted(root.rglob("*.npz"))
    if not clip_files:
        raise ValueError(f"No .npz sequence clips found under {root}")

    clips_x: List[np.ndarray] = []
    clips_y: List[str] = []
    clips_signers: List[str] = []
    label_counts: Dict[str, int] = {}
    backend_counts: Dict[str, int] = {}
    inferred_seq_len = expected_seq_len

    for clip_path in clip_files:
        with np.load(clip_path, allow_pickle=False) as archive:
            if "frames" not in archive or "metadata_json" not in archive:
                raise ValueError(f"Invalid clip archive (missing required keys): {clip_path}")

            frames = archive["frames"].astype(np.float32, copy=False)
            meta = json.loads(str(archive["metadata_json"].item()))

        clip_schema = meta.get("schema_version")
        if clip_schema != expected_schema:
            raise ValueError(
                f"Schema mismatch in {clip_path}: expected '{expected_schema}', got '{clip_schema}'"
            )

        if frames.ndim != 2 or frames.shape[1] != expected_feature_dim:
            raise ValueError(
                f"Feature dim mismatch in {clip_path}: expected (*, {expected_feature_dim}), got {frames.shape}"
            )
        if not np.all(np.isfinite(frames)):
            raise ValueError(f"Clip {clip_path} contains NaN or Inf values.")

        if inferred_seq_len is None:
            inferred_seq_len = int(frames.shape[0])
        elif frames.shape[0] != inferred_seq_len:
            raise ValueError(
                f"Sequence length mismatch in {clip_path}: expected T={inferred_seq_len}, got {frames.shape[0]}"
            )

        label = str(meta["label"])
        backend = str(meta.get("backend", "unknown"))
        signer = str(meta.get("signer_id", "default_signer"))
        clips_x.append(frames)
        clips_y.append(label)
        clips_signers.append(signer)
        label_counts[label] = label_counts.get(label, 0) + 1
        backend_counts[backend] = backend_counts.get(backend, 0) + 1

    X = np.stack(clips_x, axis=0).astype(np.float32, copy=False)
    y = np.asarray(clips_y, dtype=str)
    primary_backend = max(backend_counts.items(), key=lambda kv: kv[1])[0] if backend_counts else "unknown"

    metadata: Dict[str, Any] = {
        "schema_version": expected_schema,
        "feature_dim": expected_feature_dim,
        "seq_len": int(inferred_seq_len or 0),
        "total_clips": int(X.shape[0]),
        "num_classes": len(label_counts),
        "labels": sorted(label_counts.keys()),
        "label_counts": dict(sorted(label_counts.items())),
        "backends": dict(sorted(backend_counts.items())),
        "primary_backend": primary_backend,
        "clip_signers": clips_signers,
        "unique_signers": sorted(set(clips_signers)),
    }
    return X, y, metadata
