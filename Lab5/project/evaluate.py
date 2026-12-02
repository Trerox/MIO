"""Evaluate saved predictions against ground-truth labels and generate error analysis."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.data import VALID_LABELS, load_image_vector, load_split_records, sha256_file

ASCII_RAMP = " .:-=+*#%@"


def _render_ascii_8x8(vec: np.ndarray) -> str:
    grid = vec.reshape(8, 8)
    lines: list[str] = []
    for row in grid:
        chars = []
        for val in row:
            idx = int(round((float(val) / 255.0) * (len(ASCII_RAMP) - 1)))
            chars.append(ASCII_RAMP[idx] * 2)
        lines.append("".join(chars))
    return "\n".join(lines)


def _save_confusion_matrix_plot(cm: np.ndarray, out_png: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(VALID_LABELS))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(d) for d in VALID_LABELS])
    ax.set_yticklabels([str(d) for d in VALID_LABELS])
    ax.set_xlabel("Przewidziana cyfra")
    ax.set_ylabel("Prawdziwa cyfra")
    ax.set_title(title)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            color = "white" if val > threshold else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _save_misclassified_grid(
    misclassified: list[dict[str, Any]],
    data_dir: Path,
    out_png: Path,
) -> None:
    if not misclassified:
        return

    n = len(misclassified)
    cols = min(5, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows), dpi=150)
    axes_arr = np.atleast_1d(axes).reshape(rows, cols)

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes_arr[r, c]
        if idx < n:
            item = misclassified[idx]
            img = load_image_vector(data_dir / item["image_path"]).reshape(8, 8)
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            short_id = item["image_id"].replace("digit-", "")
            ax.set_title(
                f"true={item['true_label']} pred={item['predicted_label']}\n{short_id}",
                fontsize=8.5,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

    fig.suptitle(f"Błędnie rozpoznane obrazy ({n})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def evaluate_predictions(
    predictions_csv: Path,
    labels_csv: Path,
    data_dir: Path,
    out_dir: Path,
    split_name: str = "test",
) -> dict[str, Any]:
    """Join predictions and ground truth by image_id and write evaluation artifacts."""
    label_records = load_split_records(labels_csv, require_labels=True)
    truth_by_id = {rec["image_id"]: rec for rec in label_records}

    pred_rows: dict[str, dict[str, str]] = {}
    with predictions_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "image_id" not in reader.fieldnames or "predicted_label" not in reader.fieldnames:
            raise ValueError(f"Predictions CSV missing required columns: {predictions_csv}")
        for row in reader:
            img_id = (row.get("image_id") or "").strip()
            if img_id in pred_rows:
                raise ValueError(f"Duplicate image_id '{img_id}' in predictions CSV")
            pred_rows[img_id] = row

    if set(pred_rows.keys()) != set(truth_by_id.keys()):
        missing = sorted(set(truth_by_id.keys()) - set(pred_rows.keys()))
        extra = sorted(set(pred_rows.keys()) - set(truth_by_id.keys()))
        raise ValueError(
            f"image_id mismatch between predictions and labels: missing={len(missing)}, extra={len(extra)}"
        )

    ordered_ids = [rec["image_id"] for rec in label_records]
    y_true = np.asarray([int(truth_by_id[i]["label"]) for i in ordered_ids], dtype=np.int64)
    y_pred = np.asarray([int(pred_rows[i]["predicted_label"]) for i in ordered_ids], dtype=np.int64)

    n_total = len(ordered_ids)
    n_correct = int(np.sum(y_true == y_pred))
    n_errors = int(n_total - n_correct)
    acc = float(accuracy_score(y_true, y_pred))

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=list(VALID_LABELS), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(VALID_LABELS))

    per_class: dict[str, Any] = {}
    for idx, digit in enumerate(VALID_LABELS):
        cls_errors = int(supp[idx] - cm[idx, idx])
        per_class[str(digit)] = {
            "support": int(supp[idx]),
            "correct": int(cm[idx, idx]),
            "errors": cls_errors,
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
        }

    directed_confusions: Counter[tuple[int, int]] = Counter()
    undirected_confusions: Counter[tuple[int, int]] = Counter()
    misclassified: list[dict[str, Any]] = []

    for img_id, yt, yp in zip(ordered_ids, y_true, y_pred):
        if int(yt) != int(yp):
            directed_confusions[(int(yt), int(yp))] += 1
            pair = (min(int(yt), int(yp)), max(int(yt), int(yp)))
            undirected_confusions[pair] += 1
            prow = pred_rows[img_id]
            margin_raw = (prow.get("decision_margin") or "").strip()
            runner_raw = (prow.get("runner_up_label") or "").strip()
            misclassified.append(
                {
                    "image_id": img_id,
                    "image_path": truth_by_id[img_id]["image_path"],
                    "true_label": int(yt),
                    "predicted_label": int(yp),
                    "runner_up_label": int(runner_raw) if runner_raw != "" else None,
                    "decision_margin": float(margin_raw) if margin_raw != "" else None,
                }
            )

    misclassified.sort(key=lambda m: (m["true_label"], m["predicted_label"], m["image_id"]))

    top_directed = [
        {"true_label": t, "predicted_label": p, "count": cnt}
        for (t, p), cnt in directed_confusions.most_common()
    ]
    top_undirected = [
        {"pair": [a, b], "count": cnt}
        for (a, b), cnt in undirected_confusions.most_common()
    ]

    out_dir.mkdir(parents=True, exist_ok=True)

    # Save confusion matrix CSV
    cm_csv_path = out_dir / f"{split_name}_confusion_matrix.csv"
    with cm_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + [str(d) for d in VALID_LABELS])
        for i, d in enumerate(VALID_LABELS):
            writer.writerow([str(d)] + [int(v) for v in cm[i]])

    # Save plots
    cm_png_path = out_dir / f"{split_name}_confusion_matrix.png"
    _save_confusion_matrix_plot(
        cm, cm_png_path, title=f"Macierz pomyłek — {split_name} (acc={acc:.4f}, błędy={n_errors}/{n_total})"
    )
    err_png_path = out_dir / f"{split_name}_misclassified_grid.png"
    _save_misclassified_grid(misclassified, data_dir=data_dir, out_png=err_png_path)

    # Save human-readable error analysis with 8x8 ASCII renderings
    err_txt_path = out_dir / f"{split_name}_error_analysis.txt"
    lines = [
        f"Split: {split_name}",
        f"Total: {n_total} | Correct: {n_correct} | Errors: {n_errors} | Accuracy: {acc:.4f} | Macro-F1: {float(np.mean(f1)):.4f}",
        "",
        "Top directed confusions (true -> pred):",
    ]
    for item in top_directed:
        lines.append(f"  {item['true_label']} -> {item['predicted_label']}: {item['count']}")
    lines.append("")
    lines.append("Misclassified images:")
    for item in misclassified:
        vec = load_image_vector(data_dir / item["image_path"])
        lines.append("-" * 48)
        lines.append(
            f"{item['image_id']} ({item['image_path']}) | "
            f"true={item['true_label']} | pred={item['predicted_label']} | "
            f"runner_up={item['runner_up_label']} | margin={item['decision_margin']}"
        )
        lines.append(_render_ascii_8x8(vec))
    err_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    metrics: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_name,
        "predictions_csv": str(predictions_csv.as_posix()),
        "predictions_csv_sha256": sha256_file(predictions_csv),
        "labels_csv": str(labels_csv.as_posix()),
        "labels_csv_sha256": sha256_file(labels_csv),
        "n_total": n_total,
        "n_correct": n_correct,
        "n_errors": n_errors,
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "top_directed_confusions": top_directed,
        "top_undirected_pairs": top_undirected,
        "misclassified": misclassified,
    }
    metrics_path = out_dir / f"{split_name}_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate digit predictions against ground truth.")
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/final"))
    parser.add_argument("--split-name", type=str, default="test")
    args = parser.parse_args()

    metrics = evaluate_predictions(
        predictions_csv=args.predictions_csv,
        labels_csv=args.labels_csv,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        split_name=args.split_name,
    )
    print(
        f"[{metrics['split']}] accuracy={metrics['accuracy']:.4f} "
        f"({metrics['n_correct']}/{metrics['n_total']} correct, {metrics['n_errors']} errors, "
        f"macro_f1={metrics['macro_f1']:.4f})"
    )


if __name__ == "__main__":
    main()
