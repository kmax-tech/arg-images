"""
Statistical significance test: is aspect-aware's prompt concreteness / imageability
significantly higher than the baselines?

Method
------
- Scores are computed per prompt (content words only, Brysbaert concreteness +
  MRC imageability).
- Runs share the same argument IDs, so we pair scores by argument_id × rank.
- Wilcoxon signed-rank test (one-sided, greater) for paired comparisons.
- Cohen's d as effect size on the paired differences.
- Falls back to Mann-Whitney U when pairing fails.

Usage
-----
    python analysis/touche_analysis/run_lexical_significance_test.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy import stats

from data.concreteness.load_concreteness import load_concreteness_lexicon
from data.imaginability.load_imaginability import load_imageability_lexicon
from data.lexicon_scoring import score_phrase, _NOUN_VERB_POS

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RUNS_ROOT        = Path("data/runs-submitted")
CONC_CSV         = Path("data/concreteness/concreteness-scores.csv")
IMAG_CSV         = Path("data/imaginability/mrc_psycholinguistic_database.csv")
IMAGEABILITY_SCALE: tuple[float, float] = (1.0, 7.0)
CONTENT_WORDS_ONLY = True
ALPHA = 0.05

BASELINE_RUNS = ["imagebaseline1.0", "imagebaseline3.5"]
TARGET_RUN    = "aspect-aware"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_scores(run_dir: Path, conc_lex: dict, imag_lex: dict) -> pd.DataFrame:
    pos_filter = _NOUN_VERB_POS if CONTENT_WORDS_ONLY else None
    rows = []
    with (run_dir / "results.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt = rec["prompt"]
            rows.append({
                "pair_key":    f"{rec['argument_id']}_{rec['rank']}",
                "argument_id": rec["argument_id"],
                "rank":        rec["rank"],
                "concreteness": score_phrase(prompt, conc_lex, pos_filter=pos_filter),
                "imageability": score_phrase(prompt, imag_lex, pos_filter=pos_filter),
            })
    return pd.DataFrame(rows)


def cohens_d(diffs: np.ndarray) -> float:
    """Cohen's d for paired differences (d = mean_diff / std_diff)."""
    return float(diffs.mean() / diffs.std(ddof=1)) if diffs.std(ddof=1) > 0 else 0.0


def wilcoxon_one_sided(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Wilcoxon signed-rank test: H1: a > b. Returns (stat, p)."""
    diffs = a - b
    diffs = diffs[diffs != 0]          # Wilcoxon requires non-zero differences
    if len(diffs) < 10:
        return float("nan"), float("nan")
    stat, p_two = stats.wilcoxon(diffs, alternative="greater")
    return float(stat), float(p_two)


def mannwhitney_one_sided(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    stat, p = stats.mannwhitneyu(a, b, alternative="greater")
    return float(stat), float(p)


def significance_label(p: float) -> str:
    if np.isnan(p):   return "n/a"
    if p < 0.001:     return "***"
    if p < 0.01:      return "**"
    if p < 0.05:      return "*"
    return "n.s."


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading lexicons...")
    conc_lex = load_concreteness_lexicon(str(CONC_CSV))
    imag_lex = load_imageability_lexicon(str(IMAG_CSV), target_scale=IMAGEABILITY_SCALE)

    run_dirs = {d.name: d for d in RUNS_ROOT.iterdir() if d.is_dir()}

    print("Scoring prompts...")
    scores: dict[str, pd.DataFrame] = {}
    for name, d in run_dirs.items():
        scores[name] = load_scores(d, conc_lex, imag_lex)
        n = len(scores[name])
        for metric in ("concreteness", "imageability"):
            vals = scores[name][metric].dropna()
            print(f"  {name:25s}  {metric:15s}  mean={vals.mean():.4f}  n={len(vals)}/{n}")

    target_df = scores[TARGET_RUN].set_index("pair_key")

    print(f"\n{'='*70}")
    print(f"Mann-Whitney U test (one-sided): {TARGET_RUN} > baseline")
    print(f"{'='*70}")
    print(f"{'Baseline':25s}  {'Metric':15s}  {'Mean diff':>10}  {'d':>6}  {'p':>8}  {'sig':>5}  {'n_a':>6}  {'n_b':>6}")
    print("-" * 90)

    for baseline in BASELINE_RUNS:
        if baseline not in scores:
            print(f"  {baseline}: not found, skipping")
            continue

        base_df = scores[baseline]

        for metric in ("concreteness", "imageability"):
            a = target_df[metric].dropna().values.astype(float)
            b = base_df[metric].dropna().values.astype(float)

            if len(a) < 10 or len(b) < 10:
                print(f"  {baseline:25s}  {metric:15s}  insufficient data")
                continue

            stat, p = mannwhitney_one_sided(a, b)
            # Cohen's d on independent samples
            pooled_std = np.sqrt((a.std(ddof=1)**2 + b.std(ddof=1)**2) / 2)
            d = float((a.mean() - b.mean()) / pooled_std) if pooled_std > 0 else 0.0
            mean_diff = float(a.mean() - b.mean())

            print(f"  {baseline:25s}  {metric:15s}  {mean_diff:+10.4f}  {d:+6.3f}  {p:8.4f}  {significance_label(p):>5}  {len(a):>6}  {len(b):>6}")

    print()
    print("Significance: *** p<0.001  ** p<0.01  * p<0.05  n.s. not significant")
    print("Effect size d: |d|<0.2 small, 0.2-0.5 medium, >0.5 large")


if __name__ == "__main__":
    main()
