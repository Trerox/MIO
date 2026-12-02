"""Integration and unit tests for training, label-free inference, and evaluation."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import evaluate_predictions
from predict import predict_csv_batch, predict_single_image
from src.models import PixelIntensityScaler
from train import train_and_save

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def test_pixel_intensity_scaler() -> None:
    scaler = PixelIntensityScaler(max_value=255.0)
    X = np.array([[0.0, 127.5, 255.0]], dtype=np.float64)
    Xt = scaler.fit_transform(X)
    assert np.allclose(Xt, [[0.0, 0.5, 1.0]])


def test_train_predict_evaluate_on_validation_without_touching_test(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    meta = train_and_save(
        train_csv=DATA_DIR / "train.csv",
        data_dir=DATA_DIR,
        out_dir=run_dir,
    )
    model_path = run_dir / "model.joblib"
    assert model_path.is_file()
    assert meta["n_train_samples"] == 600
    assert meta["validation_used_for_fit"] is False
    assert meta["test_used_for_fit"] is False

    # Create a label-free copy of validation.csv to prove inference does not need 'label'
    unlabeled_csv = tmp_path / "val_no_labels.csv"
    with (DATA_DIR / "validation.csv").open("r", encoding="utf-8", newline="") as src_f, unlabeled_csv.open(
        "w", encoding="utf-8", newline=""
    ) as dst_f:
        reader = csv.DictReader(src_f)
        writer = csv.DictWriter(dst_f, fieldnames=["image_id", "image_path"])
        writer.writeheader()
        for row in reader:
            writer.writerow({"image_id": row["image_id"], "image_path": row["image_path"]})

    pred_csv = run_dir / "val_predictions.csv"
    pred_meta = predict_csv_batch(
        model_path=model_path,
        input_csv=unlabeled_csv,
        data_dir=DATA_DIR,
        out_csv=pred_csv,
    )
    assert pred_meta["n_predictions"] == 200
    assert pred_meta["labels_read"] is False

    # Single-image CLI inference without labels
    first_row = next(csv.DictReader(unlabeled_csv.open("r", encoding="utf-8")))
    img_abs = DATA_DIR / first_row["image_path"]
    single_res = predict_single_image(model_path, img_abs)
    assert 0 <= single_res["predicted_label"] <= 9

    cli = subprocess.run(
        [sys.executable, str(PROJECT_DIR / "predict.py"), "--model", str(model_path), "--image", str(img_abs)],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"Predicted digit: {single_res['predicted_label']}" in cli.stdout

    # Evaluate predictions against validation ground truth
    metrics = evaluate_predictions(
        predictions_csv=pred_csv,
        labels_csv=DATA_DIR / "validation.csv",
        data_dir=DATA_DIR,
        out_dir=run_dir,
        split_name="validation",
    )
    assert metrics["n_total"] == 200
    assert metrics["n_correct"] == 195
    assert metrics["n_errors"] == 5
    assert (run_dir / "validation_confusion_matrix.png").is_file()
    assert (run_dir / "validation_misclassified_grid.png").is_file()
    assert (run_dir / "validation_error_analysis.txt").is_file()


def test_single_image_inference_on_synthetic_png_outside_dataset(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    train_and_save(train_csv=DATA_DIR / "train.csv", data_dir=DATA_DIR, out_dir=run_dir)
    model_path = run_dir / "model.joblib"

    # Synthetic standalone 8x8 grayscale PNG (no CSV, no label)
    synthetic_png = tmp_path / "standalone_digit.png"
    arr = np.zeros((8, 8), dtype=np.uint8)
    arr[1:7, 3:5] = 255
    Image.fromarray(arr, mode="L").save(synthetic_png)

    res = predict_single_image(model_path, synthetic_png)
    assert isinstance(res["predicted_label"], int)
    assert 0 <= res["predicted_label"] <= 9
