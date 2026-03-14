"""
Radar chart comparing systems using pre-computed means from results_table.csv.

Run run_results_table.py first to generate that CSV, then run this script.

Each axis uses its known absolute scale so proportions are truthful.

Output:
    analysis/touche_analysis/output/radar_comparison.pdf
    analysis/touche_analysis/output/radar_comparison.png

Usage:
    python analysis/touche_analysis/run_radar_visualization.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

RESULTS_CSV = Path("analysis/touche_analysis/output/results_table.csv")
OUTPUT_DIR  = Path("analysis/touche_analysis/output")

# Display order of runs in the legend (must match the 'run' column in the CSV)
SOURCE_RUNS = [
    "aspect-aware",
    "imagebaseline1.0",
    "imagebaseline3.5",
]

RUN_LABELS = {
    "aspect-aware":          "Ours",
    "imagebaseline1.0": "SD 1.0",
    "imagebaseline3.5": "SD 3.5",
}

COLORS     = ["#2196F3", "#FF5722", "#4CAF50"]
LINESTYLES = ["-",       "--",      ":"]

# Metrics to show on the radar, in display order.
# Each entry: (csv_column_stem, axis_label)
# The CSV column is  f"{stem}_mean".
RADAR_METRICS: list[tuple[str, str]] = [
    ("human_score",            "Human\nScore"),
    ("concreteness_topk",      "Concreteness\n(top-k)"),
    ("imageability_topk",      "Imageability\n(top-k)"),
    ("sbert_interpretability", "SBERT\nInterpretability"),
    ("sbert_prompt_fidelity",  "SBERT\nPrompt\nFidelity"),
    ("sbert_aspect_coverage",  "SBERT\nAspect\nCoverage"),
    ("clip_prompt_fidelity",   "CLIP\nPrompt\nFidelity"),
    ("clip_aspect_coverage",   "CLIP\nAspect\nCoverage"),
]

# Known absolute scale (lo, hi) per metric stem.
# lo maps to the inner circle (r = 0), hi maps to the outer edge (r = 1).
METRIC_RANGES: dict[str, tuple[float, float]] = {
    "human_score":            (0.0, 2.0),
    "concreteness_topk":      (1.0, 5.0),
    "imageability_topk":      (1.0, 7.0),
    "sbert_interpretability": (0.0, 1.0),
    "sbert_prompt_fidelity":  (0.0, 1.0),
    "sbert_aspect_coverage":  (0.0, 1.0),
    "clip_prompt_fidelity":   (0.0, 1.0),
    "clip_aspect_coverage":   (0.0, 1.0),
}


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_df() -> pd.DataFrame:
    """Read results_table.csv and return one row per SOURCE_RUN with metric means."""
    raw = pd.read_csv(RESULTS_CSV)
    # Keep only rows for the configured runs, in display order
    raw = raw[raw["run"].isin(SOURCE_RUNS)].copy()
    raw["run"] = pd.Categorical(raw["run"], categories=SOURCE_RUNS, ordered=True)
    raw = raw.sort_values("run").reset_index(drop=True)

    # Build a tidy frame: columns = metric stems, rows = runs
    rows = []
    for _, row in raw.iterrows():
        entry: dict = {"run": row["run"], "label": RUN_LABELS.get(row["run"], row["run"])}
        for stem, _ in RADAR_METRICS:
            col = f"{stem}_mean"
            entry[stem] = float(row[col]) if col in raw.columns and pd.notna(row.get(col)) else float("nan")
        rows.append(entry)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Map each metric to [0, 1] using its fixed absolute-scale range.
    NaN → 0 so missing runs sit at the inner circle."""
    norm = df.copy()
    for k in keys:
        col = df[k].astype(float)
        lo, hi = METRIC_RANGES.get(k, (0.0, 1.0))
        if hi > lo:
            norm[k] = ((col - lo) / (hi - lo)).clip(0.0, 1.0)
        else:
            norm[k] = col * 0 + 0.5
    return norm


# ---------------------------------------------------------------------------
# Radar chart
# ---------------------------------------------------------------------------


def radar(df: pd.DataFrame, norm_df: pd.DataFrame,
          keys: list[str], labels: list[str]):
    n = len(keys)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    from matplotlib.projections.polar import PolarAxes
    fig = plt.figure(figsize=(8, 8))
    ax: PolarAxes = fig.add_subplot(111, projection="polar")  # type: ignore[assignment]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=18)
    ax.tick_params(axis="x", pad=50)

    tick_positions = [0.25, 0.5, 0.75, 1.0]
    ax.set_yticks(tick_positions)
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], size=14, color="grey")
    ax.set_ylim(-0.05, 1.0)

    legend_handles = []
    for (_, row), (_, norm_row), color, ls in zip(
        df.iterrows(), norm_df.iterrows(), COLORS, LINESTYLES
    ):
        vals = [norm_row[k] for k in keys] + [norm_row[keys[0]]]
        ax.plot(angles, vals, color=color, linewidth=2, linestyle=ls)
        ax.fill(angles, vals, color=color, alpha=0.12)
        legend_handles.append(
            mpatches.Patch(facecolor=color, label=row["label"], linewidth=0)
        )

    # ax.set_title("", size=13, pad=20)

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(df),
        frameon=True,
        fontsize=20,
    )
    fig.subplots_adjust(bottom=0.28)
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not RESULTS_CSV.exists():
        print(f"[ERROR] {RESULTS_CSV} not found. Run run_results_table.py first.")
        return

    df = load_df()
    if df.empty:
        print(f"[ERROR] No matching runs found in {RESULTS_CSV}.")
        return

    # Only include axes where ALL runs have a value.
    # A run with NaN on any axis would otherwise be drawn at the inner circle
    # (r = 0), making it look like it scored zero rather than having missing data.
    keys, labels = [], []
    for stem, label in RADAR_METRICS:
        if stem not in df.columns or df[stem].isna().all():
            print(f"[ERROR] '{stem}' not found in CSV for any run — axis omitted.", file=sys.stderr)
            continue
        missing_runs = df.loc[df[stem].isna(), "run"].tolist()
        if missing_runs:
            print(f"[ERROR] '{stem}' missing for runs {missing_runs} — axis omitted to avoid misleading zeros.", file=sys.stderr)
            continue
        keys.append(stem)
        labels.append(label)

    if not keys:
        print("[ERROR] No metrics available to plot.")
        return

    print("\n=== Metric means ===")
    display_cols = ["label"] + keys
    print(df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    norm_df = normalize(df, keys)
    fig = radar(df, norm_df, keys, labels)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = OUTPUT_DIR / f"radar_comparison.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Saved: {path}")

    plt.show()


if __name__ == "__main__":
    main()
