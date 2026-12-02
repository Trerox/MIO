"""Train the selected handwritten digit classifier on train.csv and save artifacts."""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import PIL
import sklearn
from sklearn.metrics import accuracy_score

from src.data import load_dataset, sha256_file
from src.models import build_pipeline

DEFAULT_CONFIG: dict[str, Any] = {
    "model_family": "svm_rbf",
    "scaler": "intensity",
    "params": {"C": 10.0, "gamma": "scale"},
    "random_state": 42,
}


def train_and_save(
    train_csv: Path,
    data_dir: Path,
    out_dir: Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit the preprocessing + classifier Pipeline on train_csv and persist all artifacts."""
    cfg = dict(DEFAULT_CONFIG if config is None else config)
    image_ids, X_train, y_train = load_dataset(train_csv, data_dir=data_dir, require_labels=True)
    assert y_train is not None

    pipeline = build_pipeline(
        model_family=cfg["model_family"],
        scaler_name=cfg["scaler"],
        params=cfg.get("params", {}),
        random_state=int(cfg.get("random_state", 42)),
    )
    pipeline.fit(X_train, y_train)

    train_preds = pipeline.predict(X_train)
    train_acc = float(accuracy_score(y_train, train_preds))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(pipeline, model_path)

    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    clf = pipeline.named_steps["classifier"]
    n_support = int(np.sum(clf.n_support_)) if hasattr(clf, "n_support_") else None

    metadata: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_csv": str(train_csv.as_posix()),
        "train_csv_sha256": sha256_file(train_csv),
        "n_train_samples": len(image_ids),
        "n_features": int(X_train.shape[1]),
        "classes": [int(c) for c in pipeline.classes_],
        "config": cfg,
        "train_accuracy": round(train_acc, 4),
        "n_support_vectors": n_support,
        "model_path": str(model_path.as_posix()),
        "model_sha256": sha256_file(model_path),
        "validation_used_for_fit": False,
        "test_used_for_fit": False,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "joblib": joblib.__version__,
        },
    }
    metadata_path = out_dir / "train_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train digit classifier on train.csv.")
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/final"))
    parser.add_argument("--model-family", type=str, default=DEFAULT_CONFIG["model_family"])
    parser.add_argument("--scaler", type=str, default=DEFAULT_CONFIG["scaler"])
    parser.add_argument("--C", type=float, default=DEFAULT_CONFIG["params"]["C"])
    parser.add_argument("--gamma", type=str, default=DEFAULT_CONFIG["params"]["gamma"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["random_state"])
    args = parser.parse_args()

    params: dict[str, Any] = {}
    if args.model_family == "svm_rbf":
        params = {"C": args.C, "gamma": args.gamma}
    elif args.model_family == "logreg":
        params = {"C": args.C}

    config = {
        "model_family": args.model_family,
        "scaler": args.scaler,
        "params": params,
        "random_state": args.seed,
    }
    meta = train_and_save(
        train_csv=args.train_csv,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        config=config,
    )
    print(
        f"Saved model to {meta['model_path']} "
        f"(samples={meta['n_train_samples']}, train_acc={meta['train_accuracy']:.4f}, "
        f"support_vectors={meta['n_support_vectors']})"
    )


if __name__ == "__main__":
    main()
