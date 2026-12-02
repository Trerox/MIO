"""Unit tests for data loading, image validation, and manifest integrity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data import (
    EXPECTED_FEATURE_COUNT,
    load_dataset,
    load_image_vector,
    load_split_records,
    verify_data_manifest,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def test_manifest_integrity() -> None:
    report = verify_data_manifest(DATA_DIR)
    assert report["ok"] is True, f"Manifest audit failed: {report['errors']}"
    assert report["png_checked"] == 1000
    assert report["png_hash_mismatches"] == 0


def test_load_image_vector_valid_and_invalid(tmp_path: Path) -> None:
    sample_png = next((DATA_DIR / "images").glob("*.png"))
    vec = load_image_vector(sample_png)
    assert vec.shape == (EXPECTED_FEATURE_COUNT,)
    assert vec.dtype == np.float64
    assert 0.0 <= float(vec.min()) <= float(vec.max()) <= 255.0

    bad_size = tmp_path / "bad_size.png"
    Image.new("L", (16, 16), color=0).save(bad_size)
    with pytest.raises(ValueError, match="Expected image size"):
        load_image_vector(bad_size)

    bad_mode = tmp_path / "bad_mode.png"
    Image.new("RGB", (8, 8), color=(0, 0, 0)).save(bad_mode)
    with pytest.raises(ValueError, match="Expected 8-bit grayscale mode"):
        load_image_vector(bad_mode)


def test_load_split_without_labels_does_not_expose_label(tmp_path: Path) -> None:
    img_path = tmp_path / "digit.png"
    Image.new("L", (8, 8), color=128).save(img_path)
    csv_path = tmp_path / "unlabeled.csv"
    csv_path.write_text("image_id,image_path\nsample-1,digit.png\n", encoding="utf-8")

    records = load_split_records(csv_path, require_labels=False)
    assert len(records) == 1
    assert "label" not in records[0]

    ids, X, y = load_dataset(csv_path, data_dir=tmp_path, require_labels=False)
    assert ids == ["sample-1"]
    assert X.shape == (1, 64)
    assert y is None
