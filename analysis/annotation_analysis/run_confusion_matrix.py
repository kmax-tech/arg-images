"""
Confusion matrix between annotators at the aspect level.

Supports datasets with 2 or more annotators and any ordinal scale.
Scale is auto-detected from the data (3-point → labels 0-2, 5-point → labels 0-4).
For N > 2 annotators, all pairwise confusion matrices are averaged.

Usage:
    python -m analysis.annotation_analysis.run_confusion_matrix
    python -m analysis.annotation_analysis.run_confusion_matrix --dataset derived-comfyui
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, cohen_kappa_score


# ── loading ───────────────────────────────────────────────────────────

def _load_records(paths) -> list[dict]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    records = []
    for p in paths:
        for line in Path(p).open(encoding="utf-8"):
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _detect_scale(records: list[dict]) -> int:
    """Return number of scale points (3 or 5) by inspecting unique score values."""
    unique = set()
    for r in records:
        for ann in r.get("annotations", {}).values():
            for item in ann:
                if item.get("score") is not None:
                    unique.add(round(float(item["score"]), 6))
    # 5-point scale has 0.25 / 0.75; 3-point has only 0.0, 0.5, 1.0
    if any(v in unique for v in (0.25, 0.75)):
        return 5
    return 3


def _to_label(score: float, n_points: int) -> int:
    return round(float(score) * (n_points - 1))


def _extract_pairwise(records: list[dict], n_points: int) -> list[tuple[list[int], list[int], str, str]]:
    """
    Return list of (a1_labels, a2_labels, name_a, name_b) for every annotator pair.
    """
    # Collect per-annotator aspect scores per image
    from collections import defaultdict
    # { (image, aspect): {annotator: label} }
    data: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)

    for r in records:
        img = r["image_id"]
        for ann_id, aspects in r.get("annotations", {}).items():
            for item in aspects:
                if item.get("score") is not None:
                    key = (img, item["aspect"])
                    data[key][ann_id] = _to_label(item["score"], n_points)

    # Collect all annotator names
    all_annotators: set[str] = set()
    for ratings in data.values():
        all_annotators.update(ratings.keys())
    all_annotators = sorted(all_annotators)

    pairs = []
    for ann_a, ann_b in combinations(all_annotators, 2):
        la, lb = [], []
        for ratings in data.values():
            if ann_a in ratings and ann_b in ratings:
                la.append(ratings[ann_a])
                lb.append(ratings[ann_b])
        if la:
            pairs.append((la, lb, ann_a, ann_b))

    return pairs


# ── matrix ────────────────────────────────────────────────────────────

def compute_aggregated_confusion(pairs, n_points: int) -> np.ndarray:
    """Sum confusion matrices across all annotator pairs."""
    labels = list(range(n_points))
    cm_total = np.zeros((n_points, n_points), dtype=int)
    for la, lb, _, _ in pairs:
        cm_total += confusion_matrix(la, lb, labels=labels)
    return cm_total


def print_confusion(cm: np.ndarray, n_points: int, n_pairs: int) -> None:
    labels = list(range(n_points))
    total = cm.sum()
    label_names = {
        3: {0: "not depicted", 1: "partial", 2: "clear"},
        5: {0: "absent", 1: "weak", 2: "partial", 3: "strong", 4: "clear"},
    }.get(n_points, {i: str(i) for i in labels})

    idx = [f"{l} ({label_names[l]})" for l in labels]
    df = pd.DataFrame(cm, index=[f"A={i}" for i in idx], columns=[f"B={i}" for i in idx])

    print(f"\nConfusion matrix (counts, summed over {n_pairs} annotator pair(s))")
    print("Rows = annotator A, Cols = annotator B")
    print(df.to_string())

    agree = int(cm.diagonal().sum())
    print(f"\nTotal ratings : {total}")
    print(f"Agreement     : {agree} ({100*agree/total:.1f}%)")
    print(f"Disagreement  : {total-agree} ({100*(total-agree)/total:.1f}%)")

    print("\nRow-normalised (%):")
    row_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    df_pct = pd.DataFrame(row_norm.round(1), index=[f"A={l}" for l in labels],
                          columns=[f"B={l}" for l in labels])
    print(df_pct.to_string())


def print_pairwise_kappa(pairs, n_points: int) -> None:
    labels = [str(l) for l in range(n_points)]
    print("\nPairwise Cohen's kappa:")
    kappas = []
    for la, lb, ann_a, ann_b in pairs:
        sa = [str(x) for x in la]
        sb = [str(x) for x in lb]
        all_labels = sorted(set(sa) | set(sb))
        kappa = 1.0 if len(all_labels) == 1 else cohen_kappa_score(sa, sb, labels=all_labels)
        kappas.append(kappa)
        print(f"  {ann_a} vs {ann_b}: κ = {kappa:.3f}  (n={len(la)})")
    if len(kappas) > 1:
        print(f"  Mean κ = {np.mean(kappas):.3f}")


def plot_confusion(cm: np.ndarray, n_points: int, dataset_name: str,
                   output_path: Path | None = None) -> None:
    label_names = {
        3: ["0\nnot\ndepicted", "1\npartial", "2\nclear"],
        5: ["0\nabsent", "1\nweak", "2\npartial", "3\nstrong", "4\nclear"],
    }.get(n_points, [str(i) for i in range(n_points)])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, data, title in [
        (axes[0], cm,                                   "Counts"),
        (axes[1], cm / cm.sum(axis=1, keepdims=True),   "Row-normalised"),
    ]:
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(n_points))
        ax.set_yticks(range(n_points))
        ax.set_xticklabels(label_names, fontsize=9)
        ax.set_yticklabels(label_names, fontsize=9)
        ax.set_xlabel("Annotator B")
        ax.set_ylabel("Annotator A")
        ax.set_title(title)
        plt.colorbar(im, ax=ax)

        thresh = data.max() / 2
        for i in range(n_points):
            for j in range(n_points):
                val = data[i, j]
                text = str(int(val)) if title == "Counts" else f"{val:.2f}"
                ax.text(j, i, text, ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=10)

    fig.suptitle(f"Annotator Confusion Matrix — {dataset_name}", fontsize=13)
    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"\nSaved plot: {output_path}")
    else:
        plt.show()


# ── main ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from analysis.annotation_analysis import config as cfg

    input_paths = cfg.DATASETS[cfg.DATASET_KEY]
    dataset_name = cfg.DATASET_KEY

    missing = [p for p in input_paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"Missing input file(s): {missing}")

    print(f"Dataset: {dataset_name}")
    records = _load_records(input_paths)
    print(f"Loaded {len(records)} records")

    n_points = _detect_scale(records)
    print(f"Scale: {n_points}-point  →  labels 0–{n_points - 1}")

    pairs = _extract_pairwise(records, n_points)
    print(f"Annotator pairs: {len(pairs)}")

    print_pairwise_kappa(pairs, n_points)

    cm = compute_aggregated_confusion(pairs, n_points)
    print_confusion(cm, n_points, len(pairs))

    if cfg.SAVE_RESULTS:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        labels = list(range(n_points))
        out_csv = cfg.OUTPUT_DIR / f"confusion_matrix_{dataset_name.replace('/', '_')}.csv"
        pd.DataFrame(cm, index=[f"A={l}" for l in labels],
                     columns=[f"B={l}" for l in labels]).to_csv(out_csv)
        print(f"Saved: {out_csv}")

    out_plot = (cfg.OUTPUT_DIR / f"confusion_matrix_{dataset_name.replace('/', '_')}.png"
                if cfg.SAVE_RESULTS else None)
    plot_confusion(cm, n_points, dataset_name, output_path=out_plot)
