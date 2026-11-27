"""Load a saved pipeline and generate spam predictions without refitting or using labels."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.components import ROOT, THRESHOLD, load_model, load_split, sha, texts, write_json


def predict_raw_texts(run: Path, raw_texts: list[str], data_dir: Path | None = None) -> list[dict[str, object]]:
    """Reload the saved model pipeline and predict directly from raw email texts (no labels needed)."""
    model, _ = load_model(run, data_dir=data_dir)
    probabilities = model.predict_proba(raw_texts)[:, 1]
    return [
        {
            "p_spam": float(score),
            "prediction": "spam" if float(score) >= THRESHOLD else "ham",
        }
        for score in probabilities
    ]


def predict(run: Path, data: str, data_dir: Path | None = None) -> Path:
    if (run / "predictions.csv").exists() or (run / "prediction-metadata.json").exists():
        raise ValueError("Predictions already exist; do not overwrite evidence.")
    base_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    model, training_meta = load_model(run, data_dir=base_dir)
    rows = load_split(data, data_dir=base_dir)

    # Labels are deliberately excluded: only raw text enters the saved pipeline.
    probabilities = model.predict_proba(texts(rows))[:, 1]

    predictions_path = run / "predictions.csv"
    with predictions_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["message_id", "p_spam", "prediction"])
        for row, score in zip(rows, probabilities):
            score_f = float(score)
            writer.writerow([row["message_id"], score_f, "spam" if score_f >= THRESHOLD else "ham"])

    source_target = run / "source" / "predict.py"
    source_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "predict.py", source_target)

    write_json(
        run / "prediction-metadata.json",
        {
            "prediction_data": data,
            "data_sha256": sha(base_dir / f"{data}.csv"),
            "model_sha256": training_meta["model_sha256"],
            "predictions_sha256": sha(predictions_path),
            "predict_source_sha256": sha(ROOT / "predict.py"),
            "threshold": THRESHOLD,
        },
    )
    print(f"Saved {len(rows)} predictions to {run}. No model fitting or quality evaluation performed.")
    return predictions_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", choices=("train", "validation"), default="validation")
    args = parser.parse_args()
    try:
        predict(args.run, args.data)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
