"""
Label distribution table for annotation data.

Computes benevolent (Ben.) and strict (Str.) label distributions at two granularities:
  - Aspect Labels  : one label per (image, aspect) pair
  - Image Labels   : one label per image (combining 2 aspects)

Step 1 — Annotator merging (per aspect):
  Ben  ->  ceil(mean(ann1, ann2))   resolve disagreement by rounding up
  Str  ->  min(ann1, ann2)          resolve disagreement by lower bound

Step 2 — Aspect merging (per image, using step-1 scores):
  Image Ben  ->  ceil(mean(asp1_ben, asp2_ben))   ceiling of mean across aspects
  Image Str  ->  min(asp1_str, asp2_str)           minimum across aspects

Raw scores are on the 0.0 / 0.5 / 1.0 scale; labels are multiplied by 2 -> {0, 1, 2}.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd


# ── loading ───────────────────────────────────────────────────────────


def _load_records(jsonl_path) -> list[dict]:
    paths = [jsonl_path] if isinstance(jsonl_path, (str, Path)) else list(jsonl_path)
    records = []
    for p in paths:
        for line in Path(p).open(encoding="utf-8"):
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── score conversion ──────────────────────────────────────────────────


def _to_label(score: float) -> int:
    """Convert raw score (0.0 / 0.5 / 1.0) to integer label (0 / 1 / 2)."""
    return round(float(score) * 2)


# ── per-record computation ────────────────────────────────────────────


def compute_distributions(records: list[dict]) -> tuple[Counter, Counter, Counter, Counter]:
    """
    Returns four Counters:
        aspect_ben, aspect_str, image_ben, image_str
    Each key is an integer label in {0, 1, 2}.
    """
    aspect_ben: Counter[int] = Counter()
    aspect_str: Counter[int] = Counter()
    image_ben: Counter[int] = Counter()
    image_str: Counter[int] = Counter()

    for r in records:
        anns = r.get("annotations", {})
        annotators = [a for a in anns if anns[a]]
        if len(annotators) < 2:
            continue

        a1_id, a2_id = annotators[0], annotators[1]
        a1_aspects = {item["aspect"]: float(item["score"]) for item in anns[a1_id] if item.get("score") is not None}
        a2_aspects = {item["aspect"]: float(item["score"]) for item in anns[a2_id] if item.get("score") is not None}

        common_aspects = sorted(set(a1_aspects) & set(a2_aspects))
        if not common_aspects:
            continue

        asp_ben_labels: list[int] = []
        asp_str_labels: list[int] = []

        for aspect in common_aspects:
            s1 = _to_label(a1_aspects[aspect])
            s2 = _to_label(a2_aspects[aspect])

            ben = math.ceil((s1 + s2) / 2)
            str_ = min(s1, s2)

            aspect_ben[ben] += 1
            aspect_str[str_] += 1

            asp_ben_labels.append(ben)
            asp_str_labels.append(str_)

        # Image-level: combine aspects
        image_ben[math.ceil(sum(asp_ben_labels) / len(asp_ben_labels))] += 1
        image_str[min(asp_str_labels)] += 1

    return aspect_ben, aspect_str, image_ben, image_str


# ── formatting ────────────────────────────────────────────────────────


def _fmt(count: int, total: int) -> str:
    pct = 100.0 * count / total if total else 0.0
    return f"{count} ({pct:.0f}%)"


def print_distribution_table(
    aspect_ben: Counter,
    aspect_str: Counter,
    image_ben: Counter,
    image_str: Counter,
) -> None:
    labels = [0, 1, 2]

    asp_total = sum(aspect_ben.values())
    img_total = sum(image_ben.values())

    print("\nLabel Distribution Table")
    print("=" * 72)
    print(f"{'L':<4}  {'Aspect Ben.':<18}  {'Aspect Str.':<18}  {'Image Ben.':<18}  {'Image Str.'}")
    print("-" * 72)

    for lbl in labels:
        ab = _fmt(aspect_ben[lbl], asp_total)
        as_ = _fmt(aspect_str[lbl], asp_total)
        ib = _fmt(image_ben[lbl], img_total)
        is_ = _fmt(image_str[lbl], img_total)
        print(f"{lbl:<4}  {ab:<18}  {as_:<18}  {ib:<18}  {is_}")

    print("-" * 72)
    print(f"{'TOT':<4}  {asp_total:<18}  {asp_total:<18}  {img_total:<18}  {img_total}")
    print("=" * 72)


def render_latex_table(
    aspect_ben: Counter,
    aspect_str: Counter,
    image_ben: Counter,
    image_str: Counter,
    caption: str = (
        "Aspect-level and image-level label distributions under benevolent (Benev.) "
        "and strict aggregation across 1,920 images spanning 27 topics and 128 arguments. "
        "L~=~0: not depicted, L~=~1: partial, L~=~2: clear depiction. "
        "Benevolent resolves annotator disagreement by rounding up; "
        "strict takes the minimum of the two ratings."
    ),
    label: str = "table-annotation-metrics",
) -> str:
    labels = [0, 1, 2]
    asp_total = sum(aspect_ben.values())
    img_total = sum(image_ben.values())

    def cell(count: int, total: int, bold: bool = False) -> str:
        pct = 100.0 * count / total if total else 0.0
        inner = f"{count} ({pct:.0f}\\%)"
        return f"\\textbf{{{inner}}}" if bold else inner

    asp_ben_max = max(labels, key=lambda label_value: aspect_ben[label_value])
    asp_str_max = max(labels, key=lambda label_value: aspect_str[label_value])
    img_ben_max = max(labels, key=lambda label_value: image_ben[label_value])
    img_str_max = max(labels, key=lambda label_value: image_str[label_value])

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular}{l@{\hskip 4pt}|cc|cc}",
        r"\toprule",
        r"& \multicolumn{2}{c}{\textbf{Aspect Labels}} & \multicolumn{2}{c}{\textbf{Image Labels}} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"\textbf{L} & \textbf{Benev.} & \textbf{Strict} & \textbf{Benev.} & \textbf{Strict} \\",
        r"\midrule",
    ]

    for lbl in labels:
        ab  = cell(aspect_ben[lbl], asp_total, lbl == asp_ben_max)
        as_ = cell(aspect_str[lbl], asp_total, lbl == asp_str_max)
        ib  = cell(image_ben[lbl],  img_total, lbl == img_ben_max)
        is_ = cell(image_str[lbl],  img_total, lbl == img_str_max)
        lines.append(f"{lbl} & {ab} & {as_} & {ib} & {is_} \\\\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def print_latex_table(
    aspect_ben: Counter,
    aspect_str: Counter,
    image_ben: Counter,
    image_str: Counter,
) -> None:
    print("\n% Full LaTeX table")
    print(render_latex_table(aspect_ben, aspect_str, image_ben, image_str))


def to_dataframe(
    aspect_ben: Counter,
    aspect_str: Counter,
    image_ben: Counter,
    image_str: Counter,
) -> pd.DataFrame:
    labels = [0, 1, 2]
    asp_total = sum(aspect_ben.values())
    img_total = sum(image_ben.values())

    rows = []
    for lbl in labels:
        rows.append({
            "label": lbl,
            "aspect_ben_count": aspect_ben[lbl],
            "aspect_ben_pct": 100.0 * aspect_ben[lbl] / asp_total if asp_total else 0.0,
            "aspect_str_count": aspect_str[lbl],
            "aspect_str_pct": 100.0 * aspect_str[lbl] / asp_total if asp_total else 0.0,
            "image_ben_count": image_ben[lbl],
            "image_ben_pct": 100.0 * image_ben[lbl] / img_total if img_total else 0.0,
            "image_str_count": image_str[lbl],
            "image_str_pct": 100.0 * image_str[lbl] / img_total if img_total else 0.0,
        })
    return pd.DataFrame(rows)


# ── main ──────────────────────────────────────────────────────────────


if __name__ == "__main__":
    from analysis.annotation_analysis import config as cfg

    input_paths = cfg.DATASETS[cfg.DATASET_KEY]

    missing = [p for p in input_paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"Missing input file(s): {missing}")

    records = _load_records(input_paths)
    print(f"Loaded {len(records)} records")

    aspect_ben, aspect_str, image_ben, image_str = compute_distributions(records)

    print_distribution_table(aspect_ben, aspect_str, image_ben, image_str)
    print_latex_table(aspect_ben, aspect_str, image_ben, image_str)

    df = to_dataframe(aspect_ben, aspect_str, image_ben, image_str)

    if cfg.SAVE_RESULTS:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = cfg.OUTPUT_DIR / "label_distribution.csv"
        df.to_csv(out, index=False)
        print(f"\nSaved: {out}")
