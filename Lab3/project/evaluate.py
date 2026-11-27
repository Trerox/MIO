"""Join saved predictions with reference labels by message_id and compute planned metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.components import ROOT, load_split, read_predictions, score_predictions, sha, write_json


def evaluate(run: Path, reference: str, data_dir: Path | None = None) -> dict[str, int | float]:
    if (run / "metrics.json").exists() or (run / "evaluation-metadata.json").exists():
        raise ValueError("Evaluation already exists; do not overwrite evidence.")
    base_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    predictions, _ = read_predictions(run)
    rows = load_split(reference, data_dir=base_dir)
    result = score_predictions(predictions, rows)

    source_target = run / "source" / "evaluate.py"
    source_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "evaluate.py", source_target)

    write_json(run / "metrics.json", result)
    write_json(
        run / "evaluation-metadata.json",
        {
            "reference_data": reference,
            "reference_sha256": sha(base_dir / f"{reference}.csv"),
            "predictions_sha256": sha(run / "predictions.csv"),
            "evaluate_source_sha256": sha(ROOT / "evaluate.py"),
        },
    )
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", choices=("train", "validation"), default="validation")
    args = parser.parse_args()
    try:
        evaluate(args.run, args.reference)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
