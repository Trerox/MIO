"""Audit tests ensuring check_run validates clean runs and catches tampered artifacts."""

from __future__ import annotations

import shutil
from pathlib import Path

from check_run import audit_run

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
FINAL_RUN_DIR = PROJECT_DIR / "runs" / "final"


def test_audit_passes_on_final_run() -> None:
    if not FINAL_RUN_DIR.is_dir():
        return
    report = audit_run(FINAL_RUN_DIR, DATA_DIR)
    assert report["ok"] is True, f"Audit failed: {report['errors']}"
    assert report["recomputed_test_correct"] + report["recomputed_test_errors"] == 200


def test_audit_detects_tampered_predictions(tmp_path: Path) -> None:
    if not FINAL_RUN_DIR.is_dir():
        return
    copied_run = tmp_path / "run_copy"
    shutil.copytree(FINAL_RUN_DIR, copied_run)

    pred_file = copied_run / "test_predictions.csv"
    text = pred_file.read_text(encoding="utf-8")
    pred_file.write_text(text + "\n", encoding="utf-8")

    report = audit_run(copied_run, DATA_DIR)
    assert report["ok"] is False
    assert any("out_csv_sha256" in err or "predictions_csv_sha256" in err for err in report["errors"])
