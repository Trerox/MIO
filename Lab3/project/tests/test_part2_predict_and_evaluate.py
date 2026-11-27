"""Part 2 verification tests: cold-reload prediction without refitting and metric evaluation."""
from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from evaluate import evaluate
from predict import predict, predict_raw_texts
from src.components import ROOT, counts_and_metrics, score_predictions, sha
from train import train


def test_counts_and_metrics_precision_recall():
    result = counts_and_metrics([0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
    assert result["n"] == 5
    assert result["tp"] == 2
    assert result["tn"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["errors"] == 2
    assert np.isclose(result["precision"], 2 / 3)
    assert np.isclose(result["recall"], 2 / 3)


def test_counts_and_metrics_zero_predicted_positives():
    result = counts_and_metrics([0, 1], [0, 0])
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0


def test_evaluate_joins_by_message_id_regardless_of_order():
    predictions = [
        {"message_id": "b", "prediction": "spam"},
        {"message_id": "a", "prediction": "ham"},
    ]
    references = [
        {"message_id": "a", "label": "spam"},
        {"message_id": "b", "label": "ham"},
    ]
    result = score_predictions(predictions, references)
    assert result["tp"] == 0
    assert result["tn"] == 0
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["errors"] == 2
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0

    with pytest.raises(ValueError, match="different messages"):
        score_predictions(predictions, [{"message_id": "c", "label": "ham"}])


def test_cold_reload_prediction_in_separate_process_without_refitting(tmp_path: Path):
    run_dir = tmp_path / "run_reload"
    train("train", run_dir)
    model_sha_before = sha(run_dir / "model.joblib")

    # Run predict.py in a completely fresh Python interpreter (no in-memory model state).
    proc = subprocess.run(
        [sys.executable, str(ROOT / "predict.py"), "--run", str(run_dir), "--data", "validation"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Saved 60 predictions" in proc.stdout
    assert sha(run_dir / "model.joblib") == model_sha_before

    with (run_dir / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["message_id", "p_spam", "prediction"]
        pred_rows = list(reader)
    assert len(pred_rows) == 60
    assert all(0.0 <= float(r["p_spam"]) <= 1.0 for r in pred_rows)

    # Also verify direct prediction on brand-new raw texts without any label column.
    raw_results = predict_raw_texts(
        run_dir,
        [
            "Hi team, attached is the meeting schedule for Tuesday.",
            "FREE MONEY!!! CLICK TO REMOVE $$$ NOW!!!",
        ],
    )
    assert len(raw_results) == 2
    assert raw_results[1]["p_spam"] > raw_results[0]["p_spam"]

    # Evaluate and verify overwrite protection
    metrics = evaluate(run_dir, "validation")
    assert metrics["n"] == 60
    assert metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"] == 60
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0

    with pytest.raises(ValueError, match="already exist"):
        predict(run_dir, "validation")
    with pytest.raises(ValueError, match="already exists"):
        evaluate(run_dir, "validation")
