"""
Lexicon comparison table: Concreteness and Imageability of generation prompts
under four aggregation strategies (mean, median, high-proportion, top-k mean).

Reads prompts from run directories and scores them against the Brysbaert
concreteness lexicon [1;5] and the MRC imageability lexicon [1;7].

Outputs:
  analysis/touche_analysis/output/lexicon_table.csv
  analysis/touche_analysis/output/lexicon_table.tex

Usage:
  python analysis/touche_analysis/run_lexicon_table.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

RUNS_ROOT  = Path("data/runs-submitted")
OUTPUT_DIR = Path("analysis/touche_analysis/output")
CONC_CSV   = Path("data/concreteness/concreteness-scores.csv")
IMAG_CSV   = Path("data/imaginability/mrc_psycholinguistic_database.csv")

IMAGEABILITY_SCALE       = (1.0, 7.0)
CONTENT_WORDS_ONLY       = False
CONCRETENESS_HIGH_THRESHOLD = 3.5
IMAGEABILITY_HIGH_THRESHOLD = 5.0
TOPK                     = 5

SIG_THRESHOLD  = 0.05
SHOW_SIG_MARKERS = True

ARG_IDS_TO_EXCLUDE: set[str] = {"1-1"}

ARGVIS_RUN    = "aspect-aware-clip-prompt"
BASELINE_RUNS = ["imagebaseline1.0-clip-prompt", "imagebaseline3.5-clip-prompt"]
SOURCE_RUNS   = [ARGVIS_RUN] + BASELINE_RUNS

RUN_LABELS = {
    "aspect-aware-clip-prompt":          "Ours",
    "imagebaseline1.0-clip-prompt": "SD~1.0",
    "imagebaseline3.5-clip-prompt": "SD~3.5",
}

METRIC_KEYS = [
    "concreteness", "concreteness_median", "concreteness_high_prop", "concreteness_topk",
    "imageability", "imageability_median", "imageability_high_prop", "imageability_topk",
]

# ---------------------------------------------------------------------------
# Lexicon helpers
# ---------------------------------------------------------------------------

def _load_prompts(run_dir: Path) -> dict[str, str]:
    """Return {argument_id: prompt}."""
    out: dict[str, str] = {}
    with (run_dir / "results.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            arg_id = str(rec["argument_id"])
            if arg_id in ARG_IDS_TO_EXCLUDE:
                continue
            if arg_id not in out:
                out[arg_id] = rec.get("prompt", "")
    return out


def lexicon_per_arg(prompts: dict[str, str], lexicon: dict,
                    pos_filter=None) -> dict[str, float]:
    from data.lexicon_scoring import score_phrase
    return {a: s for a, p in prompts.items()
            if (s := score_phrase(p, lexicon, pos_filter=pos_filter)) is not None}


def lexicon_median_per_arg(prompts: dict[str, str], lexicon: dict,
                            pos_filter=None) -> dict[str, float]:
    from data.lexicon_scoring import score_phrase_median
    return {a: s for a, p in prompts.items()
            if (s := score_phrase_median(p, lexicon, pos_filter=pos_filter)) is not None}


def lexicon_high_prop_per_arg(prompts: dict[str, str], lexicon: dict,
                               threshold: float, pos_filter=None) -> dict[str, float]:
    from data.lexicon_scoring import score_phrase_high_proportion
    return {a: s for a, p in prompts.items()
            if (s := score_phrase_high_proportion(p, lexicon, threshold, pos_filter=pos_filter)) is not None}


def lexicon_topk_per_arg(prompts: dict[str, str], lexicon: dict,
                          k: int, pos_filter=None) -> dict[str, float]:
    from data.lexicon_scoring import score_phrase_topk_mean
    return {a: s for a, p in prompts.items()
            if (s := score_phrase_topk_mean(p, lexicon, k, pos_filter=pos_filter)) is not None}


# ---------------------------------------------------------------------------
# Score collection
# ---------------------------------------------------------------------------

def collect_scores(run_dirs: list[Path]) -> dict[str, pd.DataFrame]:
    from data.concreteness.load_concreteness import load_concreteness_lexicon, get_concreteness_phrase
    from data.imaginability.load_imaginability import load_imageability_lexicon, get_imageability_phrase
    from data.lexicon_scoring import _NOUN_VERB_POS

    print("Loading lexicons...")
    conc_lex = load_concreteness_lexicon(str(CONC_CSV))
    imag_lex = load_imageability_lexicon(str(IMAG_CSV), target_scale=IMAGEABILITY_SCALE)
    pos_filter = _NOUN_VERB_POS if CONTENT_WORDS_ONLY else None

    per_run: dict[str, pd.DataFrame] = {}

    for run_dir in run_dirs:
        run = run_dir.name
        print(f"  Scoring {RUN_LABELS.get(run, run)}...")
        prompts = _load_prompts(run_dir)
        rows: dict[str, dict] = defaultdict(dict)

        for arg_id, v in lexicon_per_arg(prompts, conc_lex, pos_filter).items():
            rows[arg_id]["concreteness"] = v
        for arg_id, v in lexicon_per_arg(prompts, imag_lex, pos_filter).items():
            rows[arg_id]["imageability"] = v
        for arg_id, v in lexicon_median_per_arg(prompts, conc_lex, pos_filter).items():
            rows[arg_id]["concreteness_median"] = v
        for arg_id, v in lexicon_median_per_arg(prompts, imag_lex, pos_filter).items():
            rows[arg_id]["imageability_median"] = v
        for arg_id, v in lexicon_high_prop_per_arg(prompts, conc_lex, CONCRETENESS_HIGH_THRESHOLD, pos_filter).items():
            rows[arg_id]["concreteness_high_prop"] = v
        for arg_id, v in lexicon_high_prop_per_arg(prompts, imag_lex, IMAGEABILITY_HIGH_THRESHOLD, pos_filter).items():
            rows[arg_id]["imageability_high_prop"] = v
        for arg_id, v in lexicon_topk_per_arg(prompts, conc_lex, TOPK, pos_filter).items():
            rows[arg_id]["concreteness_topk"] = v
        for arg_id, v in lexicon_topk_per_arg(prompts, imag_lex, TOPK, pos_filter).items():
            rows[arg_id]["imageability_topk"] = v

        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index.name = "argument_id"
        per_run[run] = df

    return per_run


# ---------------------------------------------------------------------------
# Significance
# ---------------------------------------------------------------------------

def mann_whitney(a: pd.Series, b: pd.Series) -> float:
    common = a.index.intersection(b.index)
    x, y = a.loc[common].dropna(), b.loc[common].dropna()
    idx = x.index.intersection(y.index)
    if len(idx) < 5:
        return 1.0
    _, p = mannwhitneyu(x.loc[idx], y.loc[idx], alternative="two-sided")
    return float(p)


def significance_markers(per_run: dict[str, pd.DataFrame]) -> dict[str, dict[str, str]]:
    argvis_df = per_run[ARGVIS_RUN]
    markers_latex = [r"\dagger", r"\ddagger"]
    markers: dict[str, dict[str, str]] = {}
    for metric in METRIC_KEYS:
        markers[metric] = {run: "" for run in SOURCE_RUNS}
        if metric not in argvis_df.columns:
            continue
        sig_parts = []
        for bl_run, mk in zip(BASELINE_RUNS, markers_latex):
            bl_df = per_run.get(bl_run)
            if bl_df is not None and metric in bl_df.columns:
                if mann_whitney(argvis_df[metric], bl_df[metric]) < SIG_THRESHOLD:
                    sig_parts.append(mk)
        if sig_parts:
            markers[metric][ARGVIS_RUN] = "$^{" + "".join(sig_parts) + "}$"
    return markers


# ---------------------------------------------------------------------------
# LaTeX rendering
# ---------------------------------------------------------------------------

_METRIC_MACRO = {
    "concreteness":            "cellnumB",
    "concreteness_median":     "cellnumB",
    "concreteness_high_prop":  "cellnumA",
    "concreteness_topk":       "cellnumB",
    "imageability":            "cellnumC",
    "imageability_median":     "cellnumC",
    "imageability_high_prop":  "cellnumA",
    "imageability_topk":       "cellnumC",
}


def _fmt_cell(value: float, metric: str) -> str:
    macro = _METRIC_MACRO.get(metric, "cellnumA")
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "---"
    s = f"{value:.3f}"
    int_part, dec_part = s.split(".")
    return f"\\{macro}{{{int_part}}}{{{dec_part}}}"


def build_latex_table(per_run: dict[str, pd.DataFrame],
                      markers: dict[str, dict[str, str]]) -> str:
    means = {run: {m: per_run[run][m].mean() if m in per_run[run].columns else float("nan")
                   for m in METRIC_KEYS}
             for run in SOURCE_RUNS}

    def cell(run: str, metric: str) -> str:
        base = _fmt_cell(means[run][metric], metric)
        mk   = markers.get(metric, {}).get(run, "") if SHOW_SIG_MARKERS else ""
        return base + mk

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular}{@{}l cc cc cc cc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textit{Concreteness} [1; 5]}"
        r" & \multicolumn{4}{c}{\textit{Imageability} [1; 7]} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"System"
        r" & \shortstack{Mean} & \shortstack{Median}"
        r" & \shortstack{High\\prop.} & \shortstack{Top-$k$\\mean}"
        r" & \shortstack{Mean} & \shortstack{Median}"
        r" & \shortstack{High\\prop.} & \shortstack{Top-$k$\\mean} \\",
        r"\midrule",
    ]

    for run in SOURCE_RUNS:
        label = RUN_LABELS.get(run, run)
        cols = [
            cell(run, "concreteness"),
            cell(run, "concreteness_median"),
            cell(run, "concreteness_high_prop"),
            cell(run, "concreteness_topk"),
            cell(run, "imageability"),
            cell(run, "imageability_median"),
            cell(run, "imageability_high_prop"),
            cell(run, "imageability_topk"),
        ]
        lines.append(f"{label:<12} & " + " & ".join(cols) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Concreteness (Brysbaert, [1;~5]) and Imageability (MRC, [1;~7]) of generation "
        r"prompts under four aggregation strategies: \textit{Mean} (average over all matched words), "
        r"\textit{Median} (robust to dilution), "
        r"\textit{High prop.} (fraction of words above threshold: "
        r"$>\!" + f"{CONCRETENESS_HIGH_THRESHOLD}" + r"$ / "
        r"$>\!" + f"{IMAGEABILITY_HIGH_THRESHOLD}" + r"$), and "
        r"\textit{Top-$k$ mean} (mean of top $k=" + str(TOPK) + r"$ scoring words). "
        r"Significance on Ours: "
        r"$^\dagger$~vs.\ SD~1.0, $^\ddagger$~vs.\ SD~3.5 "
        r"(two-sided Mann-Whitney $U$, $p<" + str(SIG_THRESHOLD) + r"$).}",
        r"\label{table-lexicon-metrics}",
        r"\end{table}",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    run_dirs = [RUNS_ROOT / name for name in SOURCE_RUNS if (RUNS_ROOT / name).is_dir()]
    missing  = [name for name in SOURCE_RUNS if not (RUNS_ROOT / name).is_dir()]
    if missing:
        print(f"[WARN] Missing run directories (skipped): {missing}")
    if not run_dirs:
        print("No run directories found. Exiting.")
        return

    per_run  = collect_scores(run_dirs)
    markers  = significance_markers(per_run)

    # Console summary
    print(f"\n{'Metric':<30}" + "".join(f"{RUN_LABELS.get(r, r):>12}" for r in SOURCE_RUNS))
    print("-" * (30 + 12 * len(SOURCE_RUNS)))
    for metric in METRIC_KEYS:
        row = f"{metric:<30}"
        for run in SOURCE_RUNS:
            df = per_run[run]
            row += f"{df[metric].mean():>12.4f}" if metric in df.columns else f"{'---':>12}"
        print(row)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # CSV
    rows = []
    for run in SOURCE_RUNS:
        df = per_run[run]
        row = {"run": run, "label": RUN_LABELS.get(run, run)}
        for m in METRIC_KEYS:
            row[m] = df[m].mean() if m in df.columns else float("nan")
        rows.append(row)
    csv_path = OUTPUT_DIR / "lexicon_table.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, float_format="%.6f")
    print(f"\nSaved CSV: {csv_path}")

    # LaTeX
    latex = build_latex_table(per_run, markers)
    tex_path = OUTPUT_DIR / "lexicon_table.tex"
    tex_path.write_text(latex)
    print(f"Saved LaTeX: {tex_path}")
    print("\n=== LaTeX table ===")
    print(latex)


if __name__ == "__main__":
    main()
