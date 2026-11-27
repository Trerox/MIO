"""Part 1 verification tests: 6-feature extraction, data integrity, and training artifacts."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.components import ROOT, labels, load_model, load_split, texts
from src.features import FEATURES, SpamFeatureExtractor, extract_features_from_text
from train import train


def test_extract_features_edge_cases():
    assert extract_features_from_text("") == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # 'freedom' must NOT be counted as 'free'
    feats = extract_features_from_text("freedom money! $$ AA bbb CCCC")
    # ASCII words: freedom, money, AA, bbb, CCCC -> 5 words
    assert np.isclose(feats[0], 0.0)          # free_rate
    assert np.isclose(feats[1], 1 / 5)        # money_rate
    assert np.isclose(feats[2], 0.0)          # remove_rate
    n_chars = len("freedom money! $$ AA bbb CCCC")
    assert np.isclose(feats[3], 1 / n_chars)  # exclamation_rate
    assert np.isclose(feats[4], 2 / n_chars)  # dollar_rate
    assert np.isclose(feats[5], (2 + 4) / 2)  # capital_run_mean


def test_extract_features_no_words_only_symbols():
    text = "123 !!! $$"
    feats = extract_features_from_text(text)
    assert feats[:3] == [0.0, 0.0, 0.0]
    assert np.isclose(feats[3], 3 / len(text))
    assert np.isclose(feats[4], 2 / len(text))
    assert feats[5] == 0.0


def test_extract_features_matches_lab2_reference_if_present():
    candidates = [
        ROOT.parent.parent / "Lab2" / "project" / "data",
        ROOT.parent / "lab2-github-project" / "data",
    ]
    ref_dir = next((p for p in candidates if p.exists()), None)
    if ref_dir is None:
        pytest.skip("Lab 2 reference CSVs not present.")
    for split in ("train", "validation"):
        rows = load_split(split)
        extracted = SpamFeatureExtractor().fit_transform(texts(rows))
        with (ref_dir / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            ref_rows = list(csv.DictReader(stream))
        ref_matrix = np.asarray([[float(r[col]) for col in FEATURES] for r in ref_rows], dtype=np.float64)
        assert extracted.shape == ref_matrix.shape
        assert np.allclose(extracted, ref_matrix, rtol=0.0, atol=1e-12)


def test_label_and_id_never_enter_model_input():
    row_a = {"message_id": "spam-id-1", "label": "spam", "text": "FREE money!"}
    row_b = {"message_id": "ham-id-2", "label": "ham", "text": "FREE money!"}
    extractor = SpamFeatureExtractor().fit(texts([row_a]))
    assert np.array_equal(extractor.transform(texts([row_a])), extractor.transform(texts([row_b])))


def test_train_creates_reusable_pipeline_and_refuses_overwrite(tmp_path: Path):
    run_dir = tmp_path / "run1"
    train("train", run_dir)
    assert (run_dir / "model.joblib").exists()
    assert (run_dir / "config.json").exists()
    assert (run_dir / "metadata.json").exists()
    assert b"\r\n" not in (run_dir / "config.json").read_bytes()
    assert b"\r\n" not in (run_dir / "metadata.json").read_bytes()

    model, meta = load_model(run_dir)
    assert meta["training_data"] == "train"
    assert meta["train_rows"] == 180
    assert int(model.named_steps["standardscaler"].n_samples_seen_) == 180

    # Refuses to overwrite existing run directory
    with pytest.raises(ValueError, match="already exists"):
        train("train", run_dir)


def test_load_split_rejects_tampered_csv(tmp_path: Path):
    data_copy = tmp_path / "data"
    data_copy.mkdir()
    for name in ("train.csv", "manifest.json"):
        (data_copy / name).write_bytes((ROOT / "data" / name).read_bytes())
    # Tamper with train.csv
    with (data_copy / "train.csv").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Data differs"):
        load_split("train", data_dir=data_copy)
