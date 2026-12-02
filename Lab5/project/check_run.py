"""Audit script verifying reproducibility, artifact hashes, and no-leakage invariants."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from predict import predict_single_image
from src.data import load_split_records, sha256_file, verify_data_manifest


def audit_run(run_dir: Path, data_dir: Path) -> dict:
    errors: list[str] = []

    manifest_report = verify_data_manifest(data_dir)
    if not manifest_report["ok"]:
        errors.extend(f"manifest: {e}" for e in manifest_report["errors"])

    model_path = run_dir / "model.joblib"
    train_meta_path = run_dir / "train_metadata.json"
    test_pred_path = run_dir / "test_predictions.csv"
    test_pred_meta_path = run_dir / "test_predictions_metadata.json"
    test_metrics_path = run_dir / "test_metrics.json"

    for req in [model_path, train_meta_path, test_pred_path, test_pred_meta_path, test_metrics_path]:
        if not req.is_file():
            errors.append(f"Missing required artifact: {req}")

    if errors:
        return {"ok": False, "errors": errors}

    train_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))
    pred_meta = json.loads(test_pred_meta_path.read_text(encoding="utf-8"))
    test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))

    actual_model_sha = sha256_file(model_path)
    actual_train_sha = sha256_file(data_dir / "train.csv")
    actual_test_sha = sha256_file(data_dir / "test.csv")
    actual_pred_sha = sha256_file(test_pred_path)

    if train_meta["model_sha256"] != actual_model_sha:
        errors.append("train_metadata.json model_sha256 does not match model.joblib")
    if train_meta["train_csv_sha256"] != actual_train_sha:
        errors.append("train_metadata.json train_csv_sha256 does not match data/train.csv")
    if train_meta.get("validation_used_for_fit") is not False or train_meta.get("test_used_for_fit") is not False:
        errors.append("train_metadata.json indicates non-train split used for fitting")

    if pred_meta["model_sha256"] != actual_model_sha:
        errors.append("test_predictions_metadata.json model_sha256 does not match model.joblib")
    if pred_meta["input_csv_sha256"] != actual_test_sha:
        errors.append("test_predictions_metadata.json input_csv_sha256 does not match data/test.csv")
    if pred_meta["out_csv_sha256"] != actual_pred_sha:
        errors.append("test_predictions_metadata.json out_csv_sha256 does not match test_predictions.csv")
    if pred_meta.get("labels_read") is not False:
        errors.append("test_predictions_metadata.json indicates labels_read != False")

    if test_metrics["predictions_csv_sha256"] != actual_pred_sha:
        errors.append("test_metrics.json predictions_csv_sha256 does not match test_predictions.csv")
    if test_metrics["labels_csv_sha256"] != actual_test_sha:
        errors.append("test_metrics.json labels_csv_sha256 does not match data/test.csv")

    # Verify single-image prediction reproducibility on 5 test samples
    test_records = load_split_records(data_dir / "test.csv", require_labels=True)
    with test_pred_path.open("r", encoding="utf-8", newline="") as handle:
        pred_map = {r["image_id"]: int(r["predicted_label"]) for r in csv.DictReader(handle)}

    if len(pred_map) != 200:
        errors.append(f"Expected 200 test predictions, got {len(pred_map)}")

    for rec in test_records[:5]:
        single = predict_single_image(model_path, data_dir / rec["image_path"])
        if single["predicted_label"] != pred_map.get(rec["image_id"]):
            errors.append(
                f"Single-image prediction mismatch for {rec['image_id']}: "
                f"single={single['predicted_label']} vs batch={pred_map.get(rec['image_id'])}"
            )

    # Verify reported counts match raw join
    recomputed_correct = sum(
        1 for rec in test_records if pred_map.get(rec["image_id"]) == rec["label"]
    )
    if recomputed_correct != test_metrics["n_correct"]:
        errors.append(
            f"test_metrics n_correct={test_metrics['n_correct']} != recomputed {recomputed_correct}"
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "checked_artifacts": [
            str(model_path.as_posix()),
            str(train_meta_path.as_posix()),
            str(test_pred_path.as_posix()),
            str(test_pred_meta_path.as_posix()),
            str(test_metrics_path.as_posix()),
        ],
        "recomputed_test_correct": recomputed_correct,
        "recomputed_test_errors": len(test_records) - recomputed_correct,
        "single_image_spot_checks": 5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Lab 5 final run artifacts.")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/final"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    result = audit_run(args.run_dir, args.data_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
