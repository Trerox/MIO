"""Compare 3 candidate model families on train.csv (5-fold CV) and validation.csv.

This script intentionally NEVER reads test.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.data import load_dataset, sha256_file
from src.models import build_pipeline

CANDIDATES: list[dict[str, Any]] = [
    # Logistic Regression (linear baseline)
    {"name": "logreg_intensity_C0.1", "family": "logreg", "scaler": "intensity", "params": {"C": 0.1}},
    {"name": "logreg_intensity_C1.0", "family": "logreg", "scaler": "intensity", "params": {"C": 1.0}},
    {"name": "logreg_intensity_C10.0", "family": "logreg", "scaler": "intensity", "params": {"C": 10.0}},
    {"name": "logreg_standard_C0.1", "family": "logreg", "scaler": "standard", "params": {"C": 0.1}},
    {"name": "logreg_standard_C1.0", "family": "logreg", "scaler": "standard", "params": {"C": 1.0}},
    # SVM with RBF kernel (non-linear margin classifier)
    {"name": "svm_rbf_intensity_C1.0", "family": "svm_rbf", "scaler": "intensity", "params": {"C": 1.0, "gamma": "scale"}},
    {"name": "svm_rbf_intensity_C3.0", "family": "svm_rbf", "scaler": "intensity", "params": {"C": 3.0, "gamma": "scale"}},
    {"name": "svm_rbf_intensity_C10.0", "family": "svm_rbf", "scaler": "intensity", "params": {"C": 10.0, "gamma": "scale"}},
    {"name": "svm_rbf_standard_C1.0", "family": "svm_rbf", "scaler": "standard", "params": {"C": 1.0, "gamma": "scale"}},
    {"name": "svm_rbf_standard_C3.0", "family": "svm_rbf", "scaler": "standard", "params": {"C": 3.0, "gamma": "scale"}},
    # k-NN (instance-based distance classifier)
    {"name": "knn_intensity_k3_dist", "family": "knn", "scaler": "intensity", "params": {"n_neighbors": 3, "weights": "distance"}},
    {"name": "knn_intensity_k5_dist", "family": "knn", "scaler": "intensity", "params": {"n_neighbors": 5, "weights": "distance"}},
    {"name": "knn_intensity_k7_dist", "family": "knn", "scaler": "intensity", "params": {"n_neighbors": 7, "weights": "distance"}},
    {"name": "knn_intensity_k5_unif", "family": "knn", "scaler": "intensity", "params": {"n_neighbors": 5, "weights": "uniform"}},
    {"name": "knn_standard_k5_dist", "family": "knn", "scaler": "standard", "params": {"n_neighbors": 5, "weights": "distance"}},
]


def run_comparison(data_dir: Path, out_dir: Path, seed: int = 42) -> list[dict[str, Any]]:
    train_csv = data_dir / "train.csv"
    val_csv = data_dir / "validation.csv"

    _, X_train, y_train = load_dataset(train_csv, data_dir=data_dir, require_labels=True)
    _, X_val, y_val = load_dataset(val_csv, data_dir=data_dir, require_labels=True)
    assert y_train is not None and y_val is not None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results: list[dict[str, Any]] = []

    for cand in CANDIDATES:
        pipe = build_pipeline(
            model_family=cand["family"],
            scaler_name=cand["scaler"],
            params=cand["params"],
            random_state=seed,
        )
        t0 = time.perf_counter()
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        val_pred = pipe.predict(X_val)
        infer_ms = (time.perf_counter() - t1) * 1000.0

        train_acc = float(accuracy_score(y_train, pipe.predict(X_train)))
        val_acc = float(accuracy_score(y_val, val_pred))
        val_errors = int(np.sum(val_pred != y_val))
        val_macro_f1 = float(f1_score(y_val, val_pred, average="macro"))

        results.append(
            {
                "name": cand["name"],
                "family": cand["family"],
                "scaler": cand["scaler"],
                "params": cand["params"],
                "cv5_mean_acc": round(float(cv_scores.mean()), 4),
                "cv5_std_acc": round(float(cv_scores.std()), 4),
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
                "val_correct": int(len(y_val) - val_errors),
                "val_errors": val_errors,
                "val_macro_f1": round(val_macro_f1, 4),
                "cv_and_fit_ms": round(fit_ms, 1),
                "val_infer_ms": round(infer_ms, 2),
            }
        )

    results.sort(key=lambda r: (r["val_acc"], r["cv5_mean_acc"], -r["val_errors"]), reverse=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "train_csv": str(train_csv),
        "train_sha256": sha256_file(train_csv),
        "validation_csv": str(val_csv),
        "validation_sha256": sha256_file(val_csv),
        "test_used": False,
        "cv_folds": 5,
        "seed": seed,
        "results": results,
    }
    (out_dir / "candidate_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    csv_fields = [
        "name",
        "family",
        "scaler",
        "cv5_mean_acc",
        "cv5_std_acc",
        "train_acc",
        "val_acc",
        "val_correct",
        "val_errors",
        "val_macro_f1",
        "cv_and_fit_ms",
        "val_infer_ms",
    ]
    with (out_dir / "candidate_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in csv_fields})

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare candidate models on train/validation.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/model_selection"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results = run_comparison(args.data_dir, args.out_dir, seed=args.seed)
    print(f"{'Candidate':<26} {'Scaler':<10} {'CV5':>12} {'Train':>7} {'ValAcc':>7} {'ValErr':>6} {'ValF1':>7}")
    print("-" * 82)
    for r in results:
        cv_str = f"{r['cv5_mean_acc']:.4f}±{r['cv5_std_acc']:.4f}"
        print(
            f"{r['name']:<26} {r['scaler']:<10} {cv_str:>12} "
            f"{r['train_acc']:>7.4f} {r['val_acc']:>7.4f} {r['val_errors']:>6d} {r['val_macro_f1']:>7.4f}"
        )


if __name__ == "__main__":
    main()
