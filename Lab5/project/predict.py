"""Run inference with a saved digit classifier on a single 8x8 PNG or a CSV batch.

This script never trains a model and never reads the 'label' column.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.data import load_dataset, load_image_vector, load_split_records, sha256_file


def _extract_predictions_with_margins(
    model: Any, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return predicted labels plus optional runner-up class and decision margin."""
    preds = np.asarray(model.predict(X), dtype=np.int64)
    classes = np.asarray(model.classes_, dtype=np.int64)

    scores: np.ndarray | None = None
    if hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function(X), dtype=np.float64)
        if raw_scores.ndim == 2 and raw_scores.shape[1] == len(classes):
            scores = raw_scores
    elif hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(X), dtype=np.float64)

    if scores is None:
        return preds, None, None

    order = np.argsort(scores, axis=1)
    top1_idx = order[:, -1]
    top2_idx = order[:, -2]
    runner_up = classes[top2_idx]
    margin = scores[np.arange(len(X)), top1_idx] - scores[np.arange(len(X)), top2_idx]
    return preds, runner_up, margin


def predict_single_image(model_path: Path, image_path: Path) -> dict[str, Any]:
    """Predict a single 8x8 grayscale PNG without labels or retraining."""
    model = joblib.load(model_path)
    vec = load_image_vector(image_path).reshape(1, -1)
    preds, runner_up, margin = _extract_predictions_with_margins(model, vec)

    result: dict[str, Any] = {
        "image_path": str(image_path.as_posix()),
        "predicted_label": int(preds[0]),
    }
    if runner_up is not None and margin is not None:
        result["runner_up_label"] = int(runner_up[0])
        result["decision_margin"] = round(float(margin[0]), 4)
    return result


def predict_csv_batch(
    model_path: Path,
    input_csv: Path,
    data_dir: Path,
    out_csv: Path,
) -> dict[str, Any]:
    """Predict all images listed in input_csv without reading any 'label' column."""
    model = joblib.load(model_path)
    records = load_split_records(input_csv, require_labels=False)
    image_ids, X, y = load_dataset(input_csv, data_dir=data_dir, require_labels=False)
    assert y is None

    preds, runner_up, margin = _extract_predictions_with_margins(model, X)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_id", "image_path", "predicted_label", "runner_up_label", "decision_margin"]
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx, rec in enumerate(records):
            writer.writerow(
                {
                    "image_id": image_ids[idx],
                    "image_path": rec["image_path"],
                    "predicted_label": int(preds[idx]),
                    "runner_up_label": "" if runner_up is None else int(runner_up[idx]),
                    "decision_margin": "" if margin is None else f"{float(margin[idx]):.4f}",
                }
            )

    metadata: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path.as_posix()),
        "model_sha256": sha256_file(model_path),
        "input_csv": str(input_csv.as_posix()),
        "input_csv_sha256": sha256_file(input_csv),
        "out_csv": str(out_csv.as_posix()),
        "out_csv_sha256": sha256_file(out_csv),
        "n_predictions": len(records),
        "labels_read": False,
    }
    meta_path = out_csv.with_name(f"{out_csv.stem}_metadata.json")
    meta_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict digit(s) using a saved model artifact without retraining."
    )
    parser.add_argument("--model", type=Path, default=Path("runs/final/model.joblib"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path, help="Path to a single 8x8 grayscale PNG.")
    mode.add_argument("--input-csv", type=Path, help="Path to a CSV with image_id and image_path.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-csv", type=Path, default=Path("runs/final/test_predictions.csv"))
    parser.add_argument("--json", action="store_true", help="Print JSON output for single image.")
    args = parser.parse_args()

    if args.image is not None:
        result = predict_single_image(args.model, args.image)
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(f"Predicted digit: {result['predicted_label']}")
    else:
        meta = predict_csv_batch(
            model_path=args.model,
            input_csv=args.input_csv,
            data_dir=args.data_dir,
            out_csv=args.out_csv,
        )
        print(f"Saved {meta['n_predictions']} predictions to {meta['out_csv']}")


if __name__ == "__main__":
    main()
