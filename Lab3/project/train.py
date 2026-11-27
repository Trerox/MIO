"""Fit the planned 6-feature spam classifier pipeline on a labeled split; save no predictions."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import shutil
import sys
import warnings

import joblib
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.components import (
    BASELINE_C,
    EXPECTED_CONFIG,
    RANDOM_STATE,
    ROOT,
    TRAIN_SOURCE_FILES,
    labels,
    load_split,
    sha,
    texts,
    write_json,
)
from src.features import SpamFeatureExtractor


def build_pipeline():
    return make_pipeline(
        SpamFeatureExtractor(),
        StandardScaler(),
        LogisticRegression(
            C=BASELINE_C,
            solver="lbfgs",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
    )


def train(data: str, out: Path, data_dir: Path | None = None) -> Path:
    if out.exists():
        raise ValueError(f"Output directory already exists: {out}; preserve earlier evidence.")
    base_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    rows = load_split(data, data_dir=base_dir)
    model = build_pipeline()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(texts(rows), labels(rows))

    out.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, out / "model.joblib")
    write_json(out / "config.json", EXPECTED_CONFIG)

    source_dir = out / "source"
    for rel_name in TRAIN_SOURCE_FILES:
        target = source_dir / rel_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel_name, target)

    write_json(
        out / "metadata.json",
        {
            "training_data": data,
            "train_sha256": sha(base_dir / f"{data}.csv"),
            "train_rows": len(rows),
            "model_sha256": sha(out / "model.joblib"),
            "config_sha256": sha(out / "config.json"),
            "source_sha256": {rel_name: sha(ROOT / rel_name) for rel_name in TRAIN_SOURCE_FILES},
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
        },
    )
    print(f"Saved fitted model pipeline to {out}; training rows: {len(rows)}. Quality has not been evaluated.")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("train", "validation"), default="train")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        train(args.data, args.out)
    except (ValueError, OSError, ConvergenceWarning) as error:
        parser.exit(1, f"Error: {error}\n")
