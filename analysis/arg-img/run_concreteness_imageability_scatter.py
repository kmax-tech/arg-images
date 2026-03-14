"""
Scatter plot: prompt concreteness vs. imageability, one point per prompt,
colored by generation method (run directory name).

X-axis: Brysbaert concreteness (1–5 scale)
Y-axis: MRC imageability (normalized to 1–5 scale)
Color:  Run / generation method

Output:
    analysis/touche_analysis/output/concreteness_imageability_scatter.pdf
    analysis/touche_analysis/output/concreteness_imageability_scatter.png
    analysis/touche_analysis/output/concreteness_imageability_scatter.csv

Usage:
    python analysis/touche_analysis/run_concreteness_imageability_scatter.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.concreteness.load_concreteness import load_concreteness_lexicon, get_concreteness_phrase
from data.imaginability.load_imaginability import load_imageability_lexicon, get_imageability_phrase
from analysis.aspect_evaluation.visualization.viz_utils import save_figure

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RUNS_ROOT   = Path("data/runs-submitted")
CONC_CSV    = Path("data/concreteness/concreteness-scores.csv")
IMAG_CSV    = Path("data/imaginability/mrc_psycholinguistic_database.csv")
OUTPUT_DIR  = Path("analysis/touche_analysis/output")

# Human-readable labels for each run directory name
RUN_LABELS = {
    "aspect-aware":          "Aspect-based (ours)",
    "imagebaseline1.0": "SD 1.0 Baseline",
    "imagebaseline3.5": "SD 3.5 Baseline",
}

COLORS = ["#2196F3", "#FF5722", "#4CAF50"]

FIGURE_SIZE  = (7, 5.5)
MARKER       = "x"
MARKER_SIZE  = 40
MARKER_ALPHA = 0.7
DPI          = 300
SHOW_PLOT    = True


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_prompts(run_dir: Path) -> list[str]:
    path = run_dir / "results.jsonl"
    with path.open() as f:
        return [json.loads(line)["prompt"] for line in f if line.strip()]


def score_prompts(
    prompts: list[str],
    conc_lex: dict,
    imag_lex: dict,
) -> pd.DataFrame:
    rows = []
    for prompt in prompts:
        conc = get_concreteness_phrase(prompt, conc_lex)
        imag = get_imageability_phrase(prompt, imag_lex)
        if conc is not None and imag is not None:
            rows.append({"prompt": prompt, "concreteness": conc, "imageability": imag})
    return pd.DataFrame(rows)


def collect(run_dirs: list[Path], conc_lex: dict, imag_lex: dict) -> pd.DataFrame:
    parts = []
    for run_dir in run_dirs:
        run = run_dir.name
        label = RUN_LABELS.get(run, run)
        print(f"  Scoring {label}...")
        prompts = load_prompts(run_dir)
        df = score_prompts(prompts, conc_lex, imag_lex)
        df["run"]   = run
        df["label"] = label
        print(f"    {len(df)}/{len(prompts)} prompts scored (both lexicons)")
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    labels = df["label"].unique()
    color_map = {label: COLORS[i % len(COLORS)] for i, label in enumerate(labels)}

    for label, group in df.groupby("label"):
        ax.scatter(
            group["concreteness"],
            group["imageability"],
            label=label,
            color=color_map[label],
            marker=MARKER,
            s=MARKER_SIZE,
            alpha=MARKER_ALPHA,
        )

    ax.set_xlabel("Prompt concreteness (Brysbaert, 1–5)")
    ax.set_ylabel("Prompt imageability (MRC, normalized 1–5)")
    ax.set_title("Concreteness vs. Imageability per Prompt")
    ax.legend(title="Generation method", frameon=True, fontsize=9)

    # Per-run summary stats as annotations
    summary_lines = []
    for label, group in df.groupby("label"):
        summary_lines.append(
            f"{label}: conc={group['concreteness'].mean():.2f}, "
            f"imag={group['imageability'].mean():.2f} (n={len(group)})"
        )
    print("\nPer-run means:")
    for line in summary_lines:
        print(f"  {line}")

    # Correlation
    r = np.corrcoef(df["concreteness"], df["imageability"])[0, 1]
    ax.annotate(
        f"r = {r:.3f} (overall)",
        xy=(0.03, 0.95),
        xycoords="axes fraction",
        fontsize=8,
        color="grey",
    )

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading lexicons...")
    conc_lex = load_concreteness_lexicon(str(CONC_CSV))
    imag_lex = load_imageability_lexicon(str(IMAG_CSV))

    run_dirs = sorted(d for d in RUNS_ROOT.iterdir() if d.is_dir())
    if not run_dirs:
        print(f"No run directories found in {RUNS_ROOT}", file=sys.stderr)
        sys.exit(1)

    print("\nCollecting scores...")
    df = collect(run_dirs, conc_lex, imag_lex)

    print(f"\nTotal prompts scored: {len(df)}")

    fig = plot(df)

    save_figure(fig, OUTPUT_DIR, "concreteness_imageability_scatter", dpi=DPI, df=df)

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
