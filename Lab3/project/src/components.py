"""Shared data loading, integrity checks, and artifact helpers."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from src.features import FEATURES

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.5
BASELINE_C = 0.01
RANDOM_STATE = 2026
TRAIN_SOURCE_FILES = (
    "src/__init__.py",
    "src/features.py",
    "src/components.py",
    "train.py",
)
EXPECTED_CONFIG: dict[str, Any] = {
    "model": "SpamFeatureExtractor + StandardScaler + LogisticRegression",
    "C": BASELINE_C,
    "features": FEATURES,
    "threshold": THRESHOLD,
    "random_state": RANDOM_STATE,
}


def sha(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path: Path | str) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"message_id", "text", "label"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Expected CSV columns {sorted(required)}, got {reader.fieldnames}.")
        rows = list(reader)
    if not rows or any(r["label"] not in ("ham", "spam") for r in rows):
        raise ValueError("Expected nonempty labeled messages with labels 'ham' or 'spam'.")
    if len({r["message_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate message identifiers.")
    return rows


def texts(rows: Sequence[dict[str, str]]) -> list[str]:
    """Explicit allowlist: only raw message text enters the model pipeline."""
    return [row["text"] for row in rows]


def labels(rows: Sequence[dict[str, str]]) -> np.ndarray:
    return np.asarray([int(row["label"] == "spam") for row in rows], dtype=np.int64)


def load_split(name: str, data_dir: Path | None = None) -> list[dict[str, str]]:
    base_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    path = base_dir / f"{name}.csv"
    manifest_path = base_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if path.name not in manifest["files"]:
        raise ValueError(f"Unknown dataset split: {name}")
    if sha(path) != manifest["files"][path.name]["sha256"]:
        raise ValueError("Data differs from the supplied split: " + name)
    return read_rows(path)


def counts_and_metrics(y: Sequence[int], predicted: Sequence[int]) -> dict[str, int | float]:
    if len(y) != len(predicted):
        raise ValueError("Reference labels and predictions have different lengths.")
    tp = sum(int(a == 1 and b == 1) for a, b in zip(y, predicted))
    tn = sum(int(a == 0 and b == 0) for a, b in zip(y, predicted))
    fp = sum(int(a == 0 and b == 1) for a, b in zip(y, predicted))
    fn = sum(int(a == 1 and b == 0) for a, b in zip(y, predicted))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return {
        "n": len(y),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "errors": fp + fn,
        "precision": precision,
        "recall": recall,
    }


def write_json(path: Path | str, value: Any) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_model(run: Path, data_dir: Path | None = None):
    meta = read_json(run / "metadata.json")
    config = read_json(run / "config.json")
    if sha(run / "model.joblib") != meta["model_sha256"] or sha(run / "config.json") != meta["config_sha256"]:
        raise ValueError("Model or configuration changed after training.")
    if config != EXPECTED_CONFIG:
        raise ValueError("Model configuration differs from the planned Lab 2 specification.")
    if set(meta["source_sha256"]) != set(TRAIN_SOURCE_FILES):
        raise ValueError("Incomplete training source record.")
    for rel_name, digest in meta["source_sha256"].items():
        if sha(run / "source" / rel_name) != digest or sha(ROOT / rel_name) != digest:
            raise ValueError("Source changed after training: " + rel_name)
    base_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    training = load_split(meta["training_data"], data_dir=base_dir)
    if sha(base_dir / f"{meta['training_data']}.csv") != meta["train_sha256"]:
        raise ValueError("Training data changed.")
    model = joblib.load(run / "model.joblib")
    scaler = model.named_steps["standardscaler"]
    clf = model.named_steps["logisticregression"]
    if clf.C != BASELINE_C or int(scaler.n_samples_seen_) != meta["train_rows"] or len(training) != meta["train_rows"]:
        raise ValueError("Model and training record disagree.")
    return model, meta


def read_predictions(run: Path):
    with (run / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [r["message_id"] for r in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError("Expected nonempty, unique predictions.")
    if any(r["prediction"] not in ("ham", "spam") for r in rows):
        raise ValueError("Invalid predicted label.")
    meta = read_json(run / "prediction-metadata.json")
    if sha(run / "predictions.csv") != meta["predictions_sha256"]:
        raise ValueError("Predictions changed after generation.")
    return rows, meta


def score_predictions(predictions: Sequence[dict[str, str]], references: Sequence[dict[str, str]]) -> dict[str, int | float]:
    reference_by_id = {r["message_id"]: r["label"] for r in references}
    if {r["message_id"] for r in predictions} != set(reference_by_id):
        raise ValueError("Predictions and reference labels describe different messages.")
    actual = [int(reference_by_id[r["message_id"]] == "spam") for r in predictions]
    predicted = [int(r["prediction"] == "spam") for r in predictions]
    return counts_and_metrics(actual, predicted)
