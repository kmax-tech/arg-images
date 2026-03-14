"""
Distribution of aspect-level and image-level scores across all annotated images.

Aspect score  = mean of two annotator ratings per aspect  (scale 0–2)
Image score   = mean of the two aspect scores             (scale 0–2)

Bins: [0, 0.5) | [0.5, 1.0) | [1.0, 1.5) | [1.5, 2.0]

Output:
    analysis/touche_analysis/output/dataset_score_distribution.tex
    analysis/touche_analysis/output/dataset_score_distribution.csv

Usage:
    python analysis/touche_dataset_analysis.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR       = Path("analysis/touche_analysis/output")

BINS   = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]
LABELS = [r"$[0,\ 0.5)$", r"$[0.5,\ 1.0)$", r"$[1.0,\ 1.5)$", r"$[1.5,\ 2.0]$"]


# ---------------------------------------------------------------------------
# Score computation
# ---------------------------------------------------------------------------

def compute_scores(path: Path, excluded_arg_ids: set[str] | None = None) -> tuple[list[float], list[float]]:
    """Return (aspect_scores, image_scores) — both on 0–2 scale."""
    excluded_arg_ids = excluded_arg_ids or set()
    aspect_scores: list[float] = []
    image_scores:  list[float] = []

    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec  = json.loads(line)
            if str(rec.get("argument_id", "")) in excluded_arg_ids:
                continue
            anns = rec.get("annotations", {})

            # Collect raw scores per aspect across annotators
            aspect_raw: dict[str, list[float]] = {}
            for entries in anns.values():
                if not isinstance(entries, list):
                    continue
                for e in entries:
                    asp = e.get("aspect")
                    sc  = e.get("score")
                    if asp is not None and sc is not None:
                        aspect_raw.setdefault(str(asp), []).append(float(sc))

            if not aspect_raw:
                print(
                    f"Warning: no aspect scores found for record {rec.get('image_id', '<unknown>')}",
                    file=sys.stderr,
                )
                continue

            # Per aspect: mean of annotators × 2  →  0–2 scale
            per_aspect = [sum(v) / len(v) * 2.0 for v in aspect_raw.values() if v]
            aspect_scores.extend(per_aspect)

            # Per image: mean of aspect scores
            image_scores.append(sum(per_aspect) / len(per_aspect))

    return aspect_scores, image_scores


# ---------------------------------------------------------------------------
# Binning
# ---------------------------------------------------------------------------

def bin_scores(scores: list[float]) -> list[int]:
    """Count scores falling in each bin. Last bin is closed on the right."""
    counts = []
    for lo, hi in BINS:
        if hi == BINS[-1][1]:   # last bin: include 2.0
            counts.append(sum(lo <= s <= hi for s in scores))
        else:
            counts.append(sum(lo <= s < hi for s in scores))
    return counts


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def fmt(count: int, total: int, bold: bool = False) -> str:
    pct = 100.0 * count / total if total else 0.0
    inner = f"{count} ({pct:.0f}\\%)"
    return f"\\textbf{{{inner}}}" if bold else inner


def build_latex(asp_counts: list[int], img_counts: list[int]) -> str:
    asp_total = sum(asp_counts)
    img_total = sum(img_counts)
    asp_max   = max(asp_counts)
    img_max   = max(img_counts)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{} l@{\hspace{2em}} c @{\hspace{2em}} c@{}}",
        r"\toprule",
        r"\textbf{Range} & \textbf{Aspect Labels} & \textbf{Image Labels} \\",
        r"\midrule",
    ]

    for label, ac, ic in zip(LABELS, asp_counts, img_counts):
        a = fmt(ac, asp_total, ac == asp_max)
        i = fmt(ic, img_total, ic == img_max)
        lines.append(f"{label} & {a} & {i} \\\\")

    lines += [
        r"\midrule",
        f"\\textbf{{Total}} & \\textbf{{{asp_total} (100\\%)}} & \\textbf{{{img_total} (100\\%)}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Distribution of aspect and image scores across "
        f"{img_total:,} images. "
        r"Each image was rated by two annotators on two aspects using a "
        r"three-point scale (0\,=\,not depicted, 1\,=\,partial, 2\,=\,clear). "
        r"\textit{Aspect Labels} report the mean score per aspect across annotators; "
        r"\textit{Image Labels} report the mean across both aspects.}",
        r"\label{table-annotation-metrics}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    from analysis.annotation_analysis import config as cfg

    input_paths = [Path(p) for p in cfg.DATASETS[cfg.DATASET_KEY]]

    if len(input_paths) != 1:
        raise ValueError(f"Expected exactly one input path, got: {input_paths}")

    annotations_path = input_paths[0]
    if not annotations_path.exists():
        raise FileNotFoundError(annotations_path)

    excluded_arg_ids = {str(arg_id) for arg_id in cfg.ARG_IDS_TO_EXCLUDE if arg_id}

    print(f"Loading annotations from {annotations_path}...")
    if excluded_arg_ids:
        print(f"Excluding argument IDs: {sorted(excluded_arg_ids)}")
    asp_scores, img_scores = compute_scores(annotations_path, excluded_arg_ids)
    print(f"  aspect scores: {len(asp_scores)}  |  image scores: {len(img_scores)}")

    asp_counts = bin_scores(asp_scores)
    img_counts = bin_scores(img_scores)

    # Console summary
    asp_total = sum(asp_counts)
    img_total = sum(img_counts)
    print(f"\n{'Range':<16}  {'Aspect':>14}  {'Image':>14}")
    print("-" * 48)
    for label, ac, ic in zip(LABELS, asp_counts, img_counts):
        plain = label.replace("$", "").replace("\\", "").replace("{", "").replace("}", "")
        print(f"{plain:<16}  {ac:>5} ({100*ac/asp_total:4.1f}%)  {ic:>5} ({100*ic/img_total:4.1f}%)")
    print(f"{'Total':<16}  {asp_total:>5} (100.0%)  {img_total:>5} (100.0%)")

    # Descriptive stats
    print(f"\nAspect scores — mean={np.mean(asp_scores):.3f}  std={np.std(asp_scores):.3f}  "
          f"median={np.median(asp_scores):.3f}")
    print(f"Image  scores — mean={np.mean(img_scores):.3f}  std={np.std(img_scores):.3f}  "
          f"median={np.median(img_scores):.3f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # CSV
    df = pd.DataFrame({
        "range":          [l.replace("$", "") for l in LABELS],
        "aspect_count":   asp_counts,
        "aspect_pct":     [100 * c / asp_total for c in asp_counts],
        "image_count":    img_counts,
        "image_pct":      [100 * c / img_total for c in img_counts],
    })
    csv_path = OUTPUT_DIR / "dataset_score_distribution.csv"
    df.to_csv(csv_path, index=False, float_format="%.2f")
    print(f"\nSaved CSV: {csv_path}")

    # LaTeX
    latex = build_latex(asp_counts, img_counts)
    tex_path = OUTPUT_DIR / "dataset_score_distribution.tex"
    tex_path.write_text(latex)
    print(f"Saved LaTeX: {tex_path}")
    print("\n" + latex)


if __name__ == "__main__":
    main()
