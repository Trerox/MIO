"""Audit saved run artifacts: hashes, split disjointness, model reload, and metric agreement."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.components import (
    ROOT,
    THRESHOLD,
    counts_and_metrics,
    load_model,
    load_split,
    read_json,
    read_predictions,
    sha,
    texts,
)


def check(run: Path, data_dir: Path | None = None) -> dict[str, int | float]:
    base_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    model, training_meta = load_model(run, data_dir=base_dir)
    predictions, prediction_meta = read_predictions(run)
    evaluation_meta = read_json(run / "evaluation-metadata.json")

    assert sha(run / "source" / "predict.py") == prediction_meta["predict_source_sha256"] == sha(ROOT / "predict.py"), (
        "predict.py source changed after prediction"
    )
    assert sha(run / "source" / "evaluate.py") == evaluation_meta["evaluate_source_sha256"] == sha(ROOT / "evaluate.py"), (
        "evaluate.py source changed after evaluation"
    )

    training = load_split(training_meta["training_data"], data_dir=base_dir)
    rows = load_split(prediction_meta["prediction_data"], data_dir=base_dir)

    assert not ({r["message_id"] for r in training} & {r["message_id"] for r in rows}), (
        "Evaluation messages were used for training"
    )
    assert training_meta["training_data"] == "train", "Use the supplied training partition for fitting"
    assert prediction_meta["prediction_data"] == evaluation_meta["reference_data"] == "validation", (
        "Expected evaluation on the supplied held-out validation partition"
    )
    assert prediction_meta["data_sha256"] == evaluation_meta["reference_sha256"] == sha(base_dir / "validation.csv"), (
        "Wrong evaluation data SHA-256"
    )
    assert prediction_meta["model_sha256"] == training_meta["model_sha256"], "Wrong model identity"
    assert evaluation_meta["predictions_sha256"] == sha(run / "predictions.csv"), (
        "Evaluation references different predictions"
    )
    assert len(predictions) == len(rows), "Missing predictions"

    # Independently recompute probabilities from raw text using the reloaded pipeline.
    probabilities = model.predict_proba(texts(rows))[:, 1]
    actual_labels: list[int] = []
    predicted_labels: list[int] = []

    for row, prediction, score in zip(rows, predictions, probabilities):
        assert prediction["message_id"] == row["message_id"], "Wrong message_id or order"
        assert np.isclose(float(prediction["p_spam"]), float(score), rtol=0.0, atol=1e-12), (
            "Recorded p_spam disagrees with reloaded model"
        )
        expected = "spam" if float(score) >= THRESHOLD else "ham"
        assert prediction["prediction"] == expected, "Wrong class decision for threshold"
        actual_labels.append(int(row["label"] == "spam"))
        predicted_labels.append(int(expected == "spam"))

    recomputed = counts_and_metrics(actual_labels, predicted_labels)
    recorded = read_json(run / "metrics.json")
    assert set(recorded.keys()) == set(recomputed.keys()), "Metrics keys disagree with expected schema"
    for key in ("n", "tp", "tn", "fp", "fn", "errors"):
        assert recorded[key] == recomputed[key], f"Metrics disagree on '{key}'"
    for key in ("precision", "recall"):
        assert np.isclose(float(recorded[key]), float(recomputed[key]), rtol=0.0, atol=1e-12), (
            f"Metrics disagree on '{key}'"
        )

    print("PASS: artifacts support held-out evaluation of the saved 6-feature pipeline without data leakage.")
    return recomputed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        check(args.run)
    except (AssertionError, ValueError, KeyError, OSError) as error:
        parser.exit(1, f"FAIL: {error}\n")
