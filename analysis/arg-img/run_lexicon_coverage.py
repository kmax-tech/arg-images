"""
Count how many content words per argument claim are found in the
concreteness and imageability lexicons.

Prints per-claim counts and a summary distribution — use this to
pick a sensible top-k value.

Usage:
    python analysis/touche_analysis/run_lexicon_coverage.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.concreteness.load_concreteness import load_concreteness_lexicon
from data.imaginability.load_imaginability import load_imageability_lexicon
from data.lexicon_scoring import score_phrase_all, _NOUN_VERB_POS

CLAIMS_PATH     = Path("data/canonical/arguments_canonical.jsonl")
CONC_CSV        = Path("data/concreteness/concreteness-scores.csv")
IMAG_CSV        = Path("data/imaginability/mrc_psycholinguistic_database.csv")
IMAGEABILITY_SCALE = (1.0, 7.0)
POS_FILTER      =  None # _NOUN_VERB_POS   # nouns, verbs, proper nouns only


def load_claims() -> list[tuple[str, str]]:
    claims = []
    with CLAIMS_PATH.open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                claims.append((rec["argument_id"], rec["claim"]))
    return claims


def print_distribution(label: str, counts: list[int]) -> None:
    arr = np.array(counts)
    print(f"\n{label}")
    print(f"  n={len(arr)}  min={arr.min()}  max={arr.max()}  "
          f"mean={arr.mean():.1f}  median={np.median(arr):.0f}")
    for k in [1, 2, 3, 4, 5, 6, 7, 8, 10]:
        pct = 100.0 * (arr >= k).sum() / len(arr)
        print(f"  >= {k:2d} words: {pct:5.1f}%  ({(arr >= k).sum()}/{len(arr)})")


def main() -> None:
    print("Loading lexicons...")
    conc_lex = load_concreteness_lexicon(str(CONC_CSV))
    imag_lex = load_imageability_lexicon(str(IMAG_CSV), target_scale=IMAGEABILITY_SCALE)

    claims = load_claims()
    print(f"Loaded {len(claims)} claims.\n")

    conc_counts = []
    imag_counts = []

    print(f"{'arg_id':<10}  {'claim':<45}  {'conc_n':>6}  {'imag_n':>6}")
    print("-" * 75)

    for arg_id, claim in claims:
        n_conc = len(score_phrase_all(claim, conc_lex, pos_filter=POS_FILTER))
        n_imag = len(score_phrase_all(claim, imag_lex, pos_filter=POS_FILTER))
        conc_counts.append(n_conc)
        imag_counts.append(n_imag)
        print(f"{arg_id:<10}  {claim[:45]:<45}  {n_conc:>6}  {n_imag:>6}")

    print_distribution("Concreteness matched words per claim", conc_counts)
    print_distribution("Imageability matched words per claim", imag_counts)

    print(f"\n→ Suggested top-k: "
          f"concreteness={int(np.median(conc_counts))}, "
          f"imageability={int(np.median(imag_counts))}")


if __name__ == "__main__":
    main()
