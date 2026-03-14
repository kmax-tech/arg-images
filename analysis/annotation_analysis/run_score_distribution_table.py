"""Score distribution table for aspect and image scores.

Scoring (mean-of-mean):
  1. Per aspect:  mean of annotator scores  (raw 0..1 × 2 → 0..2 scale)
  2. Per image:   mean over aspect scores   → image score ∈ [0, 2]

Produces a distribution table over intervals [0,0.5), [0.5,1), [1,1.5), [1.5,2].

Usage:
  python analysis/annotation_analysis/run_score_distribution_table.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


# ── config ────────────────────────────────────────────────────────────

ANNOTATIONS_MERGED_JSONL = Path("data/derived/image_annotations_merged.jsonl")
OUTPUT_DIR = Path("analysis/annotation_analysis/output")
OUTPUT_CSV = OUTPUT_DIR / "score_distribution_table.csv"

ARG_IDS_TO_EXCLUDE: set[str] = {"1-1"}

INTERVALS: list[tuple[float, float, str]] = [
    (0.0, 0.5,  r"$[0.0;\ 0.5)$"),
    (0.5, 1.0,  r"$[0.5;\ 1.0)$"),
    (1.0, 1.5,  r"$[1.0;\ 1.5)$"),
    (1.5, 2.01, r"$[1.5;\ 2.0]$"),   # 2.01 upper bound to include 2.0
]


# ── scoring ───────────────────────────────────────────────────────────

def compute_scores(path: Path, exclude: set[str]) -> tuple[list[float], list[float]]:
    """Return (aspect_scores, image_scores) after applying mean-of-mean.

    aspect_scores : one value per (image, aspect) ∈ [0, 2]
    image_scores  : one value per image ∈ [0, 2]
    """
    aspect_scores: list[float] = []
    image_scores: list[float] = []

    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            arg_id = rec.get("argument_id", "")
            if str(arg_id) in exclude:
                continue

            anns = rec.get("annotations", {})
            aspect_raw: dict[str, list[float]] = defaultdict(list)
            for entries in anns.values():
                if not isinstance(entries, list):
                    continue
                for e in entries:
                    asp = e.get("aspect")
                    sc  = e.get("score")
                    if asp is not None and sc is not None:
                        aspect_raw[str(asp)].append(float(sc))

            if not aspect_raw:
                continue

            # Mean per aspect (×2 → [0,2]), then mean over aspects
            per_aspect = [sum(v) / len(v) * 2.0 for v in aspect_raw.values() if v]
            aspect_scores.extend(per_aspect)
            image_scores.append(sum(per_aspect) / len(per_aspect))

    return aspect_scores, image_scores


# ── binning ───────────────────────────────────────────────────────────

def bin_scores(scores: list[float]) -> list[int]:
    """Return per-interval counts in the order of INTERVALS."""
    counts = [0] * len(INTERVALS)
    for s in scores:
        for i, (lo, hi, _) in enumerate(INTERVALS):
            if lo <= s < hi:
                counts[i] += 1
                break
    return counts


# ── formatting ────────────────────────────────────────────────────────

def _fmt(count: int, total: int) -> str:
    pct = 100.0 * count / total if total else 0.0
    return f"{count:,} ({pct:.0f}\\%)"


def render_latex(aspect_counts: list[int], image_counts: list[int]) -> str:
    asp_total = sum(aspect_counts)
    img_total = sum(image_counts)

    lines = [
        r"\begin{table}[b]",
        r"",
        r"\centering",
        r"\small",
        r"\renewcommand{\arraystretch}{1.1}",
        r"\setlength{\tabcolsep}{12pt}",
        r"",
        r"\begin{tabular}{@{~} c @{\hspace{2em}} r@{~~}l r@{~~}l @{~}}",
        r"\toprule",
        r"",
        r"& \multicolumn{4}{c}{\bfseries Human assessment} \\",
        r"\cmidrule(l@{1em}r@{0.5em}){2-5}",
        r"",
        r"\bfseries Interval & \multicolumn{2}{@{}c}{Aspects} & \multicolumn{2}{c@{}}{Images} \\",
        r"",
        r"\midrule",
    ]

    for i, (_, _, label) in enumerate(INTERVALS):
        a_cnt = aspect_counts[i]
        img_cnt = image_counts[i]
        a_pct  = 100.0 * a_cnt  / asp_total if asp_total else 0.0
        i_pct  = 100.0 * img_cnt / img_total if img_total else 0.0
        lines.append(
            f"{label} & {a_cnt:,} & ({a_pct:.0f}\\%) & {img_cnt:,} & ({i_pct:.0f}\\%) \\\\"
        )

    lines += [
        r"",
        r"\midrule",
        f"$\\Sigma$ &\\bfseries {asp_total:,} &\\bfseries (100\\%) "
        f"&\\bfseries {img_total:,} &\\bfseries (100\\%) \\\\",
        r"",
        r"\bottomrule",
        r"\end{tabular}",
        r"",
        r"\caption{Distribution of aspect and image scores across 1,920 images "
        r"(128 claims $\times$ 3 systems $\times$ 5 images). "
        r"Each image was rated by two annotators on two aspects using a three-point scale "
        r"(0~=~not depicted, 1~=~partial, 2~=~clear). "
        r"\textit{Aspect} scores are the mean annotator score per aspect (scaled to [0;~2]); "
        r"\textit{Image} scores are the mean across both aspects.}",
        r"\label{table-annotation-scores-distribution}",
        r"",
        r"\end{table}",
    ]

    return "\n".join(lines)


def to_dataframe(aspect_counts: list[int], image_counts: list[int]) -> pd.DataFrame:
    asp_total = sum(aspect_counts)
    img_total = sum(image_counts)
    rows = []
    for i, (lo, hi, label) in enumerate(INTERVALS):
        rows.append({
            "interval": label,
            "aspect_count": aspect_counts[i],
            "aspect_pct": 100.0 * aspect_counts[i] / asp_total if asp_total else 0.0,
            "image_count": image_counts[i],
            "image_pct": 100.0 * image_counts[i] / img_total if img_total else 0.0,
        })
    rows.append({
        "interval": "total",
        "aspect_count": asp_total,
        "aspect_pct": 100.0,
        "image_count": img_total,
        "image_pct": 100.0,
    })
    return pd.DataFrame(rows)


# ── main ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not ANNOTATIONS_MERGED_JSONL.exists():
        raise FileNotFoundError(ANNOTATIONS_MERGED_JSONL)

    print(f"Loading {ANNOTATIONS_MERGED_JSONL} (excluding: {ARG_IDS_TO_EXCLUDE}) ...")
    aspect_scores, image_scores = compute_scores(ANNOTATIONS_MERGED_JSONL, ARG_IDS_TO_EXCLUDE)
    print(f"  {len(aspect_scores)} aspect scores, {len(image_scores)} image scores")

    aspect_counts = bin_scores(aspect_scores)
    image_counts  = bin_scores(image_scores)

    df = to_dataframe(aspect_counts, image_counts)
    print("\n" + df.to_string(index=False))

    latex = render_latex(aspect_counts, image_counts)
    print("\n% LaTeX table\n")
    print(latex)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, float_format="%.1f")
    print(f"\nSaved: {OUTPUT_CSV}")

    tex_path = OUTPUT_DIR / "score_distribution_table.tex"
    tex_path.write_text(latex)
    print(f"Saved: {tex_path}")
