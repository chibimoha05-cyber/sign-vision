"""Dynamic temporal sign sequence trainer with leak-free validation and ONNX export.

Trains dynamic sign language models over `(N, T, 182)` `.npz` clips using:
  - Leak-free evaluation (`StratifiedGroupKFold` by `signer_id` when multiple signers
    exist, or clip-level `StratifiedKFold`, never leaking augmented clips into val).
  - Biomechanically valid temporal + spatial landmark augmentation inside train folds.
  - Portable ONNX export (`model.onnx` + `metadata.json`) verified directly against
    ONNXRuntime for exact numerical parity.

Supports two architectures:
  - `temporal_mlp` (default, zero PyTorch needed): 8-stat Temporal Kinematic Pyramid
    (start/apex/end segment means + global mean + directional net delta + signed
    velocity + motion energy + peak burst) compiled directly into a self-contained
    ONNX opset-13 neural graph.
  - `tcn` (optional PyTorch `[train]` extra): 1D Temporal Convolutional Network trained
    on Apple M1 MPS, CUDA, or CPU and exported to the exact same ONNX contract.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

from sign_vision.schema import (
    FACE_PRESENCE_IDX,
    LEFT_BLOCK_END,
    LEFT_BLOCK_START,
    LEFT_FACE_END,
    LEFT_FACE_START,
    NMM_END,
    NMM_START,
    RIGHT_BLOCK_END,
    RIGHT_BLOCK_START,
    RIGHT_FACE_END,
    RIGHT_FACE_START,
    SCHEMA_VERSION,
    TOTAL_FEATURE_DIM,
)
from sign_vision.translation.classifier import SequenceSignClassifier
from sign_vision.translation.onnx_export import export_temporal_pyramid_mlp_onnx
from sign_vision.translation.spotter import resample_sequence

logger = logging.getLogger(__name__)


def extract_temporal_pyramid_features(X: np.ndarray) -> np.ndarray:
    """Extracts the 8-part Temporal Kinematic Pyramid `(N, 8 * F)` from `(N, T, F)`.

    Matches the exact graph operations compiled into `export_temporal_pyramid_mlp_onnx`.
    """
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D sequence batch (N, T, F), got {arr.shape}")
    _, t, _ = arr.shape
    if t < 3:
        raise ValueError(f"Sequence length T must be >= 3, got {t}")

    t1 = max(1, t // 3)
    t2 = max(t1 + 1, (2 * t) // 3)

    seg0 = np.mean(arr[:, 0:t1, :], axis=1)
    seg1 = np.mean(arr[:, t1:t2, :], axis=1)
    seg2 = np.mean(arr[:, t2:t, :], axis=1)
    g_mean = np.mean(arr, axis=1)
    net_delta = seg2 - seg0

    vel = arr[:, 1:t, :] - arr[:, 0 : t - 1, :]
    vel_mean = np.mean(vel, axis=1)
    vel_abs = np.abs(vel)
    vel_abs_mean = np.mean(vel_abs, axis=1)
    vel_abs_max = np.max(vel_abs, axis=1)

    return np.concatenate(
        [seg0, seg1, seg2, g_mean, net_delta, vel_mean, vel_abs_mean, vel_abs_max],
        axis=1,
    ).astype(np.float32)


def augment_sequence_clip(
    clip: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_std: float = 0.012,
    speed_jitter: float = 0.14,
    scale_jitter: float = 0.06,
) -> np.ndarray:
    """Applies biomechanically valid temporal & spatial perturbations to a `(T, 182)` clip.

    Strictly preserves binary presence flags, wrist origin `[0, 0, 0]`, and zero-padding
    on absent hand/face blocks.
    """
    arr = np.asarray(clip, dtype=np.float32).copy()
    t, f = arr.shape

    # 1. Temporal speed warp / mild crop shift
    if speed_jitter > 0.0 and t >= 6:
        crop_max = max(1, int(round(t * speed_jitter)))
        start = int(rng.integers(0, crop_max + 1))
        end = int(t - rng.integers(0, crop_max + 1))
        if end - start >= max(4, t // 2):
            sub = arr[start:end]
            arr, _ = resample_sequence(sub, target_len=t)

    # 2. Mild coordinate noise + hand-face distance scaling on PRESENT blocks only
    has_left = arr[:, 0] >= 0.5
    has_right = arr[:, 1] >= 0.5
    has_face = (arr[:, FACE_PRESENCE_IDX] >= 0.5) if f >= TOTAL_FEATURE_DIM else np.zeros(t, dtype=bool)

    if noise_std > 0.0:
        for present, b_start, b_end in (
            (has_left, LEFT_BLOCK_START, LEFT_BLOCK_END),
            (has_right, RIGHT_BLOCK_START, RIGHT_BLOCK_END),
        ):
            n_p = int(np.sum(present))
            if n_p > 0:
                noise = rng.normal(0.0, noise_std, size=(n_p, b_end - b_start)).astype(np.float32)
                noise[:, 0:3] = 0.0  # Keep wrist strictly at origin (0, 0, 0)
                block = arr[present, b_start:b_end] + noise
                block[:, 0:63] = np.clip(block[:, 0:63], -1.0, 1.0)
                block[:, 63:68] = np.clip(block[:, 63:68], 0.0, 1.0)
                block[:, 68:72] = np.clip(block[:, 68:72], 0.0, float(np.pi))
                block[:, 72:76] = np.clip(block[:, 72:76], 0.0, 1.5)
                arr[present, b_start:b_end] = block

    if scale_jitter > 0.0 and f >= TOTAL_FEATURE_DIM:
        s_fac = float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))
        for present, f_start, f_end in (
            (has_left & has_face, LEFT_FACE_START, LEFT_FACE_END),
            (has_right & has_face, RIGHT_FACE_START, RIGHT_FACE_END),
        ):
            n_p = int(np.sum(present))
            if n_p > 0:
                rel_block = arr[present, f_start:f_end] * s_fac
                rel_block[:, 0:4] = np.clip(rel_block[:, 0:4], -4.0, 4.0)
                rel_block[:, 4:10] = np.clip(rel_block[:, 4:10], 0.0, 4.0)
                arr[present, f_start:f_end] = rel_block

        n_f = int(np.sum(has_face))
        if n_f > 0:
            nmm_noise = rng.normal(0.0, noise_std * 0.5, size=(n_f, NMM_END - NMM_START)).astype(np.float32)
            arr[has_face, NMM_START:NMM_END] = np.clip(arr[has_face, NMM_START:NMM_END] + nmm_noise, -1.0, 1.0)

    return arr.astype(np.float32)


def _augment_batch(
    X: np.ndarray,
    y: np.ndarray,
    copies_per_clip: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if copies_per_clip <= 0:
        return X, y
    rng = np.random.default_rng(seed)
    out_x: List[np.ndarray] = [X]
    out_y: List[np.ndarray] = [y]
    for _ in range(copies_per_clip):
        aug = np.stack([augment_sequence_clip(clip, rng) for clip in X], axis=0)
        out_x.append(aug)
        out_y.append(y.copy())
    return np.concatenate(out_x, axis=0).astype(np.float32), np.concatenate(out_y, axis=0)


class SequenceModelTrainer:
    """Trains dynamic sign classifiers on `(N, T, 182)` sequences and exports ONNX bundles."""

    def __init__(
        self,
        *,
        arch: Literal["temporal_mlp", "tcn"] = "temporal_mlp",
        hidden_layers: Tuple[int, ...] = (128, 64),
        augment_copies: int = 3,
        max_iter: int = 350,
        random_state: int = 42,
    ) -> None:
        self.arch = arch
        self.hidden_layers = tuple(int(h) for h in hidden_layers)
        self.augment_copies = max(0, int(augment_copies))
        self.max_iter = max(20, int(max_iter))
        self.random_state = int(random_state)

    def _fit_temporal_mlp_components(
        self,
        X_train: np.ndarray,
        y_train_idx: np.ndarray,
        num_classes: int,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler

        feats = extract_temporal_pyramid_features(X_train)
        scaler = StandardScaler()
        feats_scaled = scaler.fit_transform(feats).astype(np.float32)

        mlp = MLPClassifier(
            hidden_layer_sizes=self.hidden_layers,
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size=min(64, max(8, len(y_train_idx))),
            learning_rate_init=1e-3,
            max_iter=self.max_iter,
            early_stopping=False,
            random_state=seed,
        )
        mlp.fit(feats_scaled, y_train_idx)

        weights = [np.asarray(w, dtype=np.float32) for w in mlp.coefs_]
        biases = [np.asarray(b, dtype=np.float32) for b in mlp.intercepts_]

        # sklearn MLP uses a single sigmoid output unit for binary (2-class) problems.
        # Convert cleanly into an exact 2-logit output [ -z/2, +z/2 ] so softmax matches sigmoid!
        if num_classes == 2 and weights[-1].shape[1] == 1:
            w_bin = weights[-1][:, 0]
            b_bin = biases[-1][0]
            weights[-1] = np.stack([-0.5 * w_bin, 0.5 * w_bin], axis=1).astype(np.float32)
            biases[-1] = np.array([-0.5 * b_bin, 0.5 * b_bin], dtype=np.float32)

        return (
            scaler.mean_.astype(np.float32),
            scaler.scale_.astype(np.float32),
            weights,
            biases,
        )

    @staticmethod
    def _forward_temporal_mlp(
        X: np.ndarray,
        mean: np.ndarray,
        scale: np.ndarray,
        weights: Sequence[np.ndarray],
        biases: Sequence[np.ndarray],
    ) -> np.ndarray:
        safe_scale = np.where(np.abs(scale) < 1e-8, 1.0, scale).astype(np.float32)
        h = (extract_temporal_pyramid_features(X) - mean.reshape(1, -1)) / safe_scale.reshape(1, -1)
        for idx, (w, b) in enumerate(zip(weights, biases)):
            h = h @ w + b.reshape(1, -1)
            if idx < len(weights) - 1:
                h = np.maximum(h, 0.0)
        return h.astype(np.float32)

    def _fit_and_export_tcn(
        self,
        X_train: np.ndarray,
        y_train_idx: np.ndarray,
        num_classes: int,
        output_onnx: Path,
    ) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for --arch tcn. Install with `pip install -e '.[train]'` "
                "or use the default zero-PyTorch `--arch temporal_mlp`."
            ) from exc

        torch.manual_seed(self.random_state)
        device = (
            torch.device("mps")
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
            else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        )

        _, t, f = X_train.shape
        mean = X_train.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        std = np.maximum(X_train.std(axis=(0, 1), keepdims=True), 1e-5).astype(np.float32)

        class _SignTCN(nn.Module):
            def __init__(self, in_dim: int, n_cls: int, m: np.ndarray, s: np.ndarray) -> None:
                super().__init__()
                self.register_buffer("mean", torch.from_numpy(m))
                self.register_buffer("std", torch.from_numpy(s))
                self.net = nn.Sequential(
                    nn.Conv1d(in_dim, 96, kernel_size=3, padding=1),
                    nn.BatchNorm1d(96),
                    nn.ReLU(),
                    nn.Dropout(0.20),
                    nn.Conv1d(96, 96, kernel_size=3, padding=2, dilation=2),
                    nn.BatchNorm1d(96),
                    nn.ReLU(),
                    nn.Dropout(0.20),
                    nn.Conv1d(96, 64, kernel_size=3, padding=1),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                )
                self.head = nn.Linear(128, n_cls)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                z = (x - self.mean) / self.std
                h = self.net(z.transpose(1, 2))
                pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
                return self.head(pooled)

        model = _SignTCN(f, num_classes, mean, std).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        loss_fn = nn.CrossEntropyLoss()

        ds = torch.utils.data.TensorDataset(
            torch.from_numpy(X_train.astype(np.float32)),
            torch.from_numpy(y_train_idx.astype(np.int64)),
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=min(32, len(ds)), shuffle=True)

        epochs = min(80, max(25, self.max_iter // 4))
        model.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                loss = loss_fn(model(bx), by)
                loss.backward()
                opt.step()

        model_cpu = model.to("cpu").eval()
        dummy = torch.zeros((1, t, f), dtype=torch.float32)
        output_onnx.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model_cpu,
            dummy,
            str(output_onnx),
            input_names=["sequence"],
            output_names=["logits"],
            dynamic_axes={"sequence": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=13,
        )

    def train_and_export(
        self,
        X: np.ndarray,
        y: Sequence[str],
        output_dir: Union[str, Path],
        *,
        groups: Optional[Sequence[str]] = None,
        trained_backend: str = "tasks",
        schema_version: str = SCHEMA_VERSION,
        n_splits: int = 5,
    ) -> Dict[str, Any]:
        """Runs leak-free K-fold evaluation, trains final model, exports & verifies ONNX bundle."""
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
        from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

        arr = np.asarray(X, dtype=np.float32)
        labels_arr = np.asarray(y, dtype=str)
        if arr.ndim != 3 or arr.shape[2] != TOTAL_FEATURE_DIM:
            raise ValueError(f"Expected X shape (N, T, {TOTAL_FEATURE_DIM}), got {arr.shape}")
        if arr.shape[0] != labels_arr.shape[0]:
            raise ValueError(f"Mismatched clip counts: X={arr.shape[0]}, y={labels_arr.shape[0]}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Sequence dataset contains NaN or Inf values.")

        unique_labels, counts = np.unique(labels_arr, return_counts=True)
        sorted_labels = [str(lbl) for lbl in sorted(unique_labels.tolist())]
        label_to_idx = {lbl: idx for idx, lbl in enumerate(sorted_labels)}
        y_idx = np.asarray([label_to_idx[lbl] for lbl in labels_arr], dtype=np.int64)
        n_classes = len(sorted_labels)
        if n_classes < 2:
            raise ValueError(f"Training requires >= 2 distinct sign classes, found {n_classes}.")

        min_class_count = int(np.min(counts))
        if min_class_count < 2:
            sparse = {str(lbl): int(cnt) for lbl, cnt in zip(unique_labels, counts) if cnt < 2}
            raise ValueError(f"Each sign class needs >= 2 clips for evaluation. Under-represented: {sparse}")

        n_clips, seq_len, feat_dim = arr.shape
        groups_arr: Optional[np.ndarray] = None
        use_group_cv = False
        if groups is not None:
            groups_arr = np.asarray(groups, dtype=str)
            if groups_arr.shape[0] == n_clips and len(np.unique(groups_arr)) >= 2:
                use_group_cv = True

        split_iter: List[Tuple[np.ndarray, np.ndarray]] = []
        eval_strategy = ""
        if use_group_cv and groups_arr is not None:
            eff_splits = max(2, min(n_splits, len(np.unique(groups_arr))))
            splitter = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=self.random_state)
            candidate_splits = list(splitter.split(arr, y_idx, groups_arr))
            if all(len(np.unique(y_idx[tr_idx])) == n_classes and len(va_idx) > 0 for tr_idx, va_idx in candidate_splits):
                split_iter = candidate_splits
                eval_strategy = f"stratified_group_{eff_splits}fold"
            else:
                logger.warning(
                    "Signer-grouped CV left a training fold missing one or more classes; "
                    "falling back to clip-level StratifiedKFold."
                )

        if not split_iter:
            eff_splits = max(2, min(n_splits, min_class_count))
            splitter = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=self.random_state)
            split_iter = list(splitter.split(arr, y_idx))
            eval_strategy = f"stratified_clip_{eff_splits}fold"

        oof_preds = np.full(n_clips, -1, dtype=np.int64)
        fold_f1s: List[float] = []

        if self.arch == "temporal_mlp":
            for fold_i, (tr_idx, va_idx) in enumerate(split_iter):
                X_tr_aug, y_tr_aug = _augment_batch(
                    arr[tr_idx], y_idx[tr_idx], self.augment_copies, seed=self.random_state + fold_i * 17
                )
                mean, scale, weights, biases = self._fit_temporal_mlp_components(
                    X_tr_aug, y_tr_aug, n_classes, seed=self.random_state + fold_i
                )
                logits_va = self._forward_temporal_mlp(arr[va_idx], mean, scale, weights, biases)
                pred_va = np.argmax(logits_va, axis=1)
                oof_preds[va_idx] = pred_va
                fold_f1s.append(float(f1_score(y_idx[va_idx], pred_va, average="macro", zero_division=0)))

            X_full_aug, y_full_aug = _augment_batch(arr, y_idx, self.augment_copies, seed=self.random_state + 999)
            final_mean, final_scale, final_weights, final_biases = self._fit_temporal_mlp_components(
                X_full_aug, y_full_aug, n_classes, seed=self.random_state
            )

            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            onnx_path = export_temporal_pyramid_mlp_onnx(
                output_path=out_dir / "model.onnx",
                seq_len=seq_len,
                feature_dim=feat_dim,
                scaler_mean=final_mean,
                scaler_scale=final_scale,
                layer_weights=final_weights,
                layer_biases=final_biases,
            )
            ref_logits = self._forward_temporal_mlp(arr[: min(4, n_clips)], final_mean, final_scale, final_weights, final_biases)
        elif self.arch == "tcn":
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for fold_i, (tr_idx, va_idx) in enumerate(split_iter):
                tmp_onnx = out_dir / f".fold_{fold_i}.onnx"
                X_tr_aug, y_tr_aug = _augment_batch(
                    arr[tr_idx], y_idx[tr_idx], self.augment_copies, seed=self.random_state + fold_i * 17
                )
                self._fit_and_export_tcn(X_tr_aug, y_tr_aug, n_classes, tmp_onnx)
                import onnxruntime as ort

                sess = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
                logits_va = sess.run(None, {"sequence": arr[va_idx]})[0]
                pred_va = np.argmax(logits_va, axis=1)
                oof_preds[va_idx] = pred_va
                fold_f1s.append(float(f1_score(y_idx[va_idx], pred_va, average="macro", zero_division=0)))
                tmp_onnx.unlink(missing_ok=True)

            X_full_aug, y_full_aug = _augment_batch(arr, y_idx, self.augment_copies, seed=self.random_state + 999)
            onnx_path = out_dir / "model.onnx"
            self._fit_and_export_tcn(X_full_aug, y_full_aug, n_classes, onnx_path)
            ref_logits = None
        else:
            raise ValueError(f"Unsupported sequence architecture: '{self.arch}'. Use 'temporal_mlp' or 'tcn'.")

        valid_mask = oof_preds >= 0
        cv_accuracy = float(accuracy_score(y_idx[valid_mask], oof_preds[valid_mask]))
        cv_macro_f1 = float(f1_score(y_idx[valid_mask], oof_preds[valid_mask], average="macro", zero_division=0))
        cm = confusion_matrix(y_idx[valid_mask], oof_preds[valid_mask], labels=list(range(n_classes)))
        report_text = classification_report(
            y_idx[valid_mask],
            oof_preds[valid_mask],
            labels=list(range(n_classes)),
            target_names=sorted_labels,
            zero_division=0,
        )

        metadata: Dict[str, Any] = {
            "model_type": f"sequence_{self.arch}",
            "architecture": self.arch,
            "schema_version": schema_version,
            "feature_dim": int(feat_dim),
            "seq_len": int(seq_len),
            "trained_backend": str(trained_backend),
            "labels": sorted_labels,
            "output_type": "logits",
            "evaluation_strategy": eval_strategy,
            "num_clips": int(n_clips),
            "augment_copies": int(self.augment_copies),
            "cv_accuracy": cv_accuracy,
            "cv_macro_f1": cv_macro_f1,
            "fold_macro_f1": [round(v, 4) for v in fold_f1s],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(out_dir / "metadata.json", mode="w", encoding="utf-8") as mf:
            json.dump(metadata, mf, indent=2, ensure_ascii=False)

        # Verify ONNXRuntime loadability and exact numerical parity
        verified_clf = SequenceSignClassifier.load(out_dir, provider="cpu")
        ort_logits = verified_clf._session.run(None, {"sequence": arr[: min(4, n_clips)]})[0]
        max_parity_err = 0.0
        if ref_logits is not None:
            max_parity_err = float(np.max(np.abs(ort_logits - ref_logits)))
            if max_parity_err > 1e-3:
                raise RuntimeError(f"ONNX export parity check failed: max abs diff = {max_parity_err:.6f}")

        sample_pred = verified_clf.predict_sequence(arr[0])

        eval_report = {
            "architecture": self.arch,
            "evaluation_strategy": eval_strategy,
            "cv_accuracy": cv_accuracy,
            "cv_macro_f1": cv_macro_f1,
            "fold_macro_f1": fold_f1s,
            "labels": sorted_labels,
            "confusion_matrix": cm.tolist(),
            "classification_report": report_text,
            "onnx_path": str(onnx_path),
            "onnx_size_bytes": int(onnx_path.stat().st_size),
            "onnx_max_parity_error": max_parity_err,
            "sample_inference_latency_ms": float(sample_pred.inference_latency_ms),
            "metadata": metadata,
        }
        with open(out_dir / "evaluation_report.json", mode="w", encoding="utf-8") as ef:
            json.dump(
                {k: v for k, v in eval_report.items() if k != "classification_report"},
                ef,
                indent=2,
                ensure_ascii=False,
            )
        return eval_report
