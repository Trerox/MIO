"""Data loading, image validation, and manifest integrity utilities."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EXPECTED_IMAGE_SIZE = (8, 8)
EXPECTED_IMAGE_MODE = "L"
EXPECTED_FEATURE_COUNT = EXPECTED_IMAGE_SIZE[0] * EXPECTED_IMAGE_SIZE[1]
VALID_LABELS = tuple(range(10))


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_image_vector(image_path: Path) -> np.ndarray:
    """Load an 8x8 8-bit grayscale PNG into a flat float64 vector of length 64.

    Values remain in the raw [0, 255] intensity range; scaling/normalization
    is performed inside the saved scikit-learn Pipeline so train and inference
    use identical preprocessing.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        if img.size != EXPECTED_IMAGE_SIZE:
            raise ValueError(
                f"Expected image size {EXPECTED_IMAGE_SIZE}, got {img.size} for {path}"
            )
        if img.mode != EXPECTED_IMAGE_MODE:
            raise ValueError(
                f"Expected 8-bit grayscale mode '{EXPECTED_IMAGE_MODE}', "
                f"got '{img.mode}' for {path}"
            )
        arr = np.asarray(img, dtype=np.float64)

    if arr.shape != (EXPECTED_IMAGE_SIZE[1], EXPECTED_IMAGE_SIZE[0]):
        raise ValueError(f"Unexpected pixel array shape {arr.shape} for {path}")

    return arr.reshape(EXPECTED_FEATURE_COUNT)


def load_split_records(
    csv_path: Path,
    require_labels: bool = True,
) -> list[dict[str, Any]]:
    """Load rows from a split CSV without touching 'label' when require_labels=False."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        required = ["image_id", "image_path"] + (["label"] if require_labels else [])
        missing = [col for col in required if col not in fieldnames]
        if missing:
            raise ValueError(f"CSV {path} is missing required columns: {missing}")

        for row_idx, row in enumerate(reader, start=2):
            image_id = (row.get("image_id") or "").strip()
            image_path = (row.get("image_path") or "").strip()
            if not image_id or not image_path:
                raise ValueError(f"Empty image_id or image_path at {path}:{row_idx}")
            if image_id in seen_ids:
                raise ValueError(f"Duplicate image_id '{image_id}' in {path}")
            seen_ids.add(image_id)

            record: dict[str, Any] = {
                "image_id": image_id,
                "image_path": image_path,
            }
            if require_labels:
                raw_label = (row.get("label") or "").strip()
                try:
                    label = int(raw_label)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid integer label '{raw_label}' at {path}:{row_idx}"
                    ) from exc
                if label not in VALID_LABELS:
                    raise ValueError(
                        f"Label {label} out of range 0..9 at {path}:{row_idx}"
                    )
                record["label"] = label

            records.append(record)

    if not records:
        raise ValueError(f"Split CSV is empty: {path}")
    return records


def load_dataset(
    csv_path: Path,
    data_dir: Path | None = None,
    require_labels: bool = True,
) -> tuple[list[str], np.ndarray, np.ndarray | None]:
    """Load image IDs, feature matrix X (N, 64), and optional labels y (N,)."""
    csv_file = Path(csv_path)
    base_dir = Path(data_dir) if data_dir is not None else csv_file.parent
    records = load_split_records(csv_file, require_labels=require_labels)

    image_ids: list[str] = []
    vectors: list[np.ndarray] = []
    labels: list[int] = []

    for rec in records:
        image_ids.append(rec["image_id"])
        vectors.append(load_image_vector(base_dir / rec["image_path"]))
        if require_labels:
            labels.append(rec["label"])

    X = np.vstack(vectors)
    y = np.asarray(labels, dtype=np.int64) if require_labels else None
    return image_ids, X, y


def verify_data_manifest(data_dir: Path) -> dict[str, Any]:
    """Audit CSV splits, PNG images, SHA-256 hashes, and split disjointness."""
    base_dir = Path(data_dir)
    manifest_path = base_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {base_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    split_summaries: dict[str, Any] = {}
    all_ids_by_split: dict[str, set[str]] = {}
    all_records_by_id: dict[str, dict[str, Any]] = {}

    for split_name, expected_info in manifest["splits"].items():
        csv_path = base_dir / f"{split_name}.csv"
        actual_sha = sha256_file(csv_path)
        if actual_sha != expected_info["sha256"]:
            errors.append(
                f"{split_name}.csv SHA-256 mismatch: expected {expected_info['sha256']}, got {actual_sha}"
            )

        records = load_split_records(csv_path, require_labels=True)
        if len(records) != expected_info["rows"]:
            errors.append(
                f"{split_name}.csv row count mismatch: expected {expected_info['rows']}, got {len(records)}"
            )

        class_counts = Counter(r["label"] for r in records)
        expected_per_class = expected_info["per_class"]
        if set(class_counts.keys()) != set(VALID_LABELS) or any(
            c != expected_per_class for c in class_counts.values()
        ):
            errors.append(
                f"{split_name}.csv class balance mismatch: {dict(sorted(class_counts.items()))}"
            )

        split_ids = {r["image_id"] for r in records}
        all_ids_by_split[split_name] = split_ids
        for r in records:
            all_records_by_id[r["image_id"]] = {**r, "split": split_name}

        split_summaries[split_name] = {
            "rows": len(records),
            "sha256_ok": actual_sha == expected_info["sha256"],
            "class_counts": {str(k): class_counts[k] for k in sorted(class_counts)},
        }

    # Verify pairwise disjointness across splits
    split_names = list(all_ids_by_split.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = all_ids_by_split[s1] & all_ids_by_split[s2]
            if overlap:
                errors.append(
                    f"Overlap between {s1} and {s2}: {len(overlap)} shared image_ids"
                )

    # Verify every PNG listed in manifest
    png_checked = 0
    png_hash_mismatches = 0
    pixel_min = 255.0
    pixel_max = 0.0
    unique_values: set[int] = set()

    for entry in manifest["images"]:
        image_id = entry["image_id"]
        split = entry["split"]
        rec = all_records_by_id.get(image_id)
        if rec is None:
            errors.append(f"Manifest image_id missing from CSVs: {image_id}")
            continue
        if rec["split"] != split or rec["label"] != entry["label"]:
            errors.append(f"Manifest metadata mismatch for {image_id}")

        img_path = base_dir / rec["image_path"]
        actual_img_sha = sha256_file(img_path)
        if actual_img_sha != entry["sha256"]:
            png_hash_mismatches += 1
            errors.append(f"PNG SHA-256 mismatch for {image_id}")

        vec = load_image_vector(img_path)
        pixel_min = min(pixel_min, float(vec.min()))
        pixel_max = max(pixel_max, float(vec.max()))
        unique_values.update(int(v) for v in np.unique(vec))
        png_checked += 1

    # Check there are no extra PNG files in data/images
    images_dir = base_dir / "images"
    disk_pngs = {p.name for p in images_dir.glob("*.png")}
    expected_pngs = {Path(r["image_path"]).name for r in all_records_by_id.values()}
    if disk_pngs != expected_pngs:
        errors.append(
            f"images/ directory mismatch: extra={len(disk_pngs - expected_pngs)}, "
            f"missing={len(expected_pngs - disk_pngs)}"
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "splits": split_summaries,
        "png_checked": png_checked,
        "png_hash_mismatches": png_hash_mismatches,
        "pixel_min": pixel_min,
        "pixel_max": pixel_max,
        "unique_pixel_levels": sorted(unique_values),
    }
