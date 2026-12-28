#!/usr/bin/env python3
"""Dynamic sequence sign classifier trainer & ONNX exporter for SignVision.

Loads recorded `(N, T, 182)` `.npz` clips (e.g., from `capture_signs.py`), runs
leak-free cross-validation (grouped by `signer_id` when multiple signers exist),
applies biomechanical data augmentation inside training folds, and exports a
portable `model.onnx` + `metadata.json` bundle verified by ONNXRuntime.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Literal, Optional

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_project_root, "src"))

from sign_vision import __version__
from sign_vision.translation.dataset import load_sequence_dataset
from sign_vision.translation.sequence_trainer import SequenceModelTrainer


def _format_confusion_matrix(labels: list[str], matrix: list[list[int]]) -> str:
    col_w = max(8, max((len(lbl) for lbl in labels), default=8) + 2)
    header = " " * col_w + "".join(f"{lbl:>{col_w}}" for lbl in labels)
    lines = [header, "-" * len(header)]
    for lbl, row in zip(labels, matrix):
        lines.append(f"{lbl:>{col_w}}" + "".join(f"{val:>{col_w}d}" for val in row))
    return "\n".join(lines)


def train_sequence_model(
    data_dir: str,
    output_dir: str = "models/iraqi_sequence",
    *,
    arch: Literal["temporal_mlp", "tcn"] = "temporal_mlp",
    seq_len: Optional[int] = None,
    augment_copies: int = 3,
    folds: int = 5,
    seed: int = 42,
) -> Path:
    """Trains, cross-validates, and exports an ONNX dynamic sequence classifier bundle."""
    print("=" * 70)
    print(f"  SIGNVISION v{__version__} - DYNAMIC SEQUENCE ONNX TRAINER")
    print("=" * 70)
    print(f"Dataset Dir:   {Path(data_dir).resolve()}")
    print(f"Architecture:  {arch}")
    print(f"Output Bundle: {Path(output_dir).resolve()}")
    print("-" * 70)

    X, y, meta = load_sequence_dataset(data_dir, expected_seq_len=seq_len)
    print(
        f"Loaded {meta['total_clips']} clips x {meta['seq_len']} frames across {meta['num_classes']} classes "
        f"(schema={meta['schema_version']}, backend={meta['primary_backend']}, signers={meta.get('unique_signers')})."
    )
    print(f"Class Distribution: {meta['label_counts']}")

    trainer = SequenceModelTrainer(
        arch=arch,
        augment_copies=augment_copies,
        random_state=seed,
    )
    report = trainer.train_and_export(
        X,
        y,
        output_dir=output_dir,
        groups=meta.get("clip_signers"),
        trained_backend=meta["primary_backend"],
        schema_version=meta["schema_version"],
        n_splits=folds,
    )

    print("\n" + "-" * 70)
    print(f"Evaluation Strategy:   {report['evaluation_strategy']}")
    print(f"CV Accuracy:           {report['cv_accuracy']:.4f}")
    print(f"CV Macro-F1:           {report['cv_macro_f1']:.4f}")
    print(f"ONNX Bundle Size:      {report['onnx_size_bytes'] / 1024.0:.1f} KB")
    print(f"ONNX Parity Max Error: {report['onnx_max_parity_error']:.2e}")
    print(f"ONNX Latency (1 clip): {report['sample_inference_latency_ms']:.3f} ms")
    print("\nPer-Class Classification Report:")
    print(report["classification_report"])
    print("Confusion Matrix (rows=true, cols=pred):")
    print(_format_confusion_matrix(report["labels"], report["confusion_matrix"]))
    print("-" * 70)
    print(f"Saved ONNX sequence bundle to: {Path(output_dir).resolve()}")
    print("=" * 70)
    return Path(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="SignVision Dynamic Sequence ONNX Classifier Trainer")
    parser.add_argument("--data", type=str, required=True, help="Directory containing recorded .npz sequence clips")
    parser.add_argument("--output-dir", type=str, default="models/iraqi_sequence", help="Output bundle directory")
    parser.add_argument("--arch", type=str, default="temporal_mlp", choices=["temporal_mlp", "tcn"], help="Model architecture")
    parser.add_argument("--seq-len", type=int, default=None, help="Expected clip length T (auto-inferred if omitted)")
    parser.add_argument("--augment", type=int, default=3, help="Augmented training copies per clip (default: 3)")
    parser.add_argument("--folds", type=int, default=5, help="Cross-validation folds (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    args = parser.parse_args()
    try:
        train_sequence_model(
            data_dir=args.data,
            output_dir=args.output_dir,
            arch=args.arch,
            seq_len=args.seq_len,
            augment_copies=args.augment,
            folds=args.folds,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"\n[SEQUENCE TRAINING ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
