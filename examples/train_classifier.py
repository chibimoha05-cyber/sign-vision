#!/usr/bin/env python3
"""Static sign language classifier training CLI for SignVision.

Loads a validated v3_154 CSV dataset, performs stratified model selection and
evaluation (`auto`, `mlp`, or `rf`), prints accuracy, macro-F1, per-class
metrics, and confusion matrix, and writes a reusable model bundle.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Literal

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_venv_python = (
    os.path.join(_project_root, ".venv", "Scripts", "python.exe")
    if sys.platform == "win32"
    else os.path.join(_project_root, ".venv", "bin", "python")
)
if os.path.exists(_venv_python) and os.environ.get("_SIGN_VISION_TRAMPOLINE") != "1":
    try:
        import sklearn  # noqa: F401
        import joblib  # noqa: F401
    except ImportError:
        os.environ["_SIGN_VISION_TRAMPOLINE"] = "1"
        os.execv(_venv_python, [_venv_python] + sys.argv)

sys.path.insert(0, os.path.join(_project_root, "src"))

from sign_vision import __version__
from sign_vision.translation.classifier import StaticSignClassifier
from sign_vision.translation.dataset import load_static_dataset


def _format_confusion_matrix(labels: list[str], matrix: list[list[int]]) -> str:
    col_w = max(8, max((len(lbl) for lbl in labels), default=8) + 2)
    header = " " * col_w + "".join(f"{lbl:>{col_w}}" for lbl in labels)
    lines = [header, "-" * len(header)]
    for lbl, row in zip(labels, matrix):
        lines.append(f"{lbl:>{col_w}}" + "".join(f"{val:>{col_w}d}" for val in row))
    return "\n".join(lines)


def train_static_model(
    data_path: str,
    output_dir: str = "models/sign_classifier",
    model_type: Literal["auto", "mlp", "rf"] = "auto",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Path:
    """Trains, evaluates, and saves a StaticSignClassifier bundle."""
    print("=" * 70)
    print(f"  SIGNVISION v{__version__} - STATIC SIGN CLASSIFIER TRAINING")
    print("=" * 70)
    print(f"Dataset CSV:   {Path(data_path).resolve()}")
    print(f"Model Policy:  {model_type}")
    print(f"Output Bundle: {Path(output_dir).resolve()}")
    print("-" * 70)

    X, y, meta = load_static_dataset(data_path)
    print(
        f"Loaded {meta['total_samples']} samples across {meta['num_classes']} classes "
        f"(schema={meta['schema_version']}, backend={meta['primary_backend']})."
    )
    print(f"Class Distribution: {meta['label_counts']}")

    if len(meta["backends"]) > 1:
        print(
            f"WARNING: Dataset mixes multiple tracking backends ({meta['backends']}). "
            "Mixing MediaPipe 3D and RTMPose 2D (Z=0) degrades generalization."
        )

    classifier = StaticSignClassifier()
    report = classifier.fit(
        X,
        y,
        model_type=model_type,
        trained_backend=meta["primary_backend"],
        schema_version=meta["schema_version"],
        test_size=test_size,
        random_state=random_state,
    )

    saved_dir = classifier.save(output_dir)

    print("\n" + "-" * 70)
    print(f"Selected Estimator: {report['selected_model_type'].upper()}")
    if report["candidate_cv_macro_f1"]:
        scores_str = ", ".join(f"{k}={v:.4f}" for k, v in report["candidate_cv_macro_f1"].items())
        print(f"Candidate CV Macro-F1: {scores_str}")
    print(f"Validation Accuracy:   {report['val_accuracy']:.4f}")
    print(f"Validation Macro-F1:   {report['val_macro_f1']:.4f}")
    print("\nPer-Class Classification Report:")
    print(report["classification_report"])
    print("Confusion Matrix (rows=true, cols=pred):")
    print(_format_confusion_matrix(report["labels"], report["confusion_matrix"]))
    print("-" * 70)
    print(f"Saved model bundle to: {saved_dir.resolve()}")
    print("=" * 70)
    return saved_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="SignVision Static Sign Language Classifier Trainer")
    parser.add_argument("--data", type=str, required=True, help="Path to recorded static dataset CSV")
    parser.add_argument(
        "--model",
        type=str,
        default="auto",
        choices=["auto", "mlp", "rf"],
        help="Estimator selection policy (default: auto)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/sign_classifier",
        help="Directory to write model.joblib and metadata.json",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Stratified validation split ratio (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    args = parser.parse_args()

    try:
        train_static_model(
            data_path=args.data,
            output_dir=args.output_dir,
            model_type=args.model,
            test_size=args.test_size,
            random_state=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[TRAINING ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
