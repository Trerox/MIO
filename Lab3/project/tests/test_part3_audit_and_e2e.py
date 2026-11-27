"""Part 3 verification tests: audit script (check_run.py) and negative security/leakage checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from check_run import check
from evaluate import evaluate
from predict import predict
from train import train


def test_check_run_passes_on_valid_end_to_end_run(tmp_path: Path):
    run_dir = tmp_path / "valid_run"
    train("train", run_dir)
    predict(run_dir, "validation")
    evaluate(run_dir, "validation")

    metrics = check(run_dir)
    assert metrics["n"] == 60
    assert metrics["tp"] == 6
    assert metrics["tn"] == 40
    assert metrics["fp"] == 0
    assert metrics["fn"] == 14
    assert metrics["errors"] == 14
    assert np.isclose(metrics["precision"], 1.0)
    assert np.isclose(metrics["recall"], 0.3)


def test_check_run_rejects_evaluation_on_training_split(tmp_path: Path):
    run_dir = tmp_path / "leaky_run"
    train("train", run_dir)
    predict(run_dir, "train")
    evaluate(run_dir, "train")

    with pytest.raises(AssertionError, match="used for training"):
        check(run_dir)


def test_check_run_rejects_tampered_predictions(tmp_path: Path):
    run_dir = tmp_path / "tampered_preds"
    train("train", run_dir)
    predict(run_dir, "validation")
    evaluate(run_dir, "validation")

    preds_path = run_dir / "predictions.csv"
    preds_path.write_text(preds_path.read_text(encoding="utf-8").replace(",ham\n", ",spam\n", 1), encoding="utf-8")

    with pytest.raises(ValueError, match="Predictions changed"):
        check(run_dir)


def test_check_run_rejects_tampered_metrics(tmp_path: Path):
    run_dir = tmp_path / "tampered_metrics"
    train("train", run_dir)
    predict(run_dir, "validation")
    evaluate(run_dir, "validation")

    metrics_path = run_dir / "metrics.json"
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    data["fp"] = 99
    metrics_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(AssertionError, match="Metrics disagree"):
        check(run_dir)
