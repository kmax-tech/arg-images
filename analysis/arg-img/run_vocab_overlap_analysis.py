"""
Vocabulary overlap / coverage analysis for aspect-based image generation prompts.

For each run, this script measures three types of coverage:

  1. MRC imageability lexicon coverage
     What fraction of content-word tokens in each prompt are found in the MRC
     psycholinguistic database?  Baseline prompts use short abstract claims;
     scenic prompts use longer visual descriptions with modern vocabulary — both
     of which may be OOV and invisible to MRC.

  2. Brysbaert concreteness lexicon coverage
     Same question for the Brysbaert (2014) concreteness norms (~40k entries).
     Larger vocabulary, so coverage is higher, but still reveals whether scenic
     rewriting adds concrete nouns absent from the smaller MRC.

  3. Aspect keyword lexical overlap
     What fraction of content-word tokens in the generation prompt appear
     (exact lemma match) in the canonical aspect keywords for that argument?
     Baselines embed the claim verbatim, so "automation" / "productivity" appear
     literally.  Scenic prompts translate to visual language ("robot arm on
     factory floor") — low lexical overlap with the abstract keywords despite
     correctly depicting the intended concept.

Per-argument examples of the token→aspect translation gap are printed and saved.

Output:
    analysis/touche_analysis/output/vocab_overlap.csv          (per-image)
    analysis/touche_analysis/output/vocab_overlap_args.csv     (per-argument)
    analysis/touche_analysis/output/vocab_overlap_run_summary.csv

Usage:
    python analysis/touche_analysis/run_vocab_overlap_analysis.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RUNS_ROOT = Path("data/runs-submitted")
CANONICAL_ASPECTS_JSONL = Path("data/canonical/arguments_canonical.jsonl")
MRC_CSV = Path("data/imaginability/mrc_psycholinguistic_database.csv")
CONCRETENESS_CSV = Path("data/concreteness/concreteness-scores.csv")
OUTPUT_DIR = Path("analysis/touche_analysis/output")

# Only score content words (nouns, verbs, proper nouns)
CONTENT_POS = {"NOUN", "VERB", "PROPN"}

# Number of per-argument examples to print
N_EXAMPLES = 5

# ---------------------------------------------------------------------------
# spaCy helpers
# ---------------------------------------------------------------------------

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _nlp


def tokenize_content_words(text: str) -> list[str]:
    """Return a list of lowercased lemmas for content-word tokens in *text*."""
    nlp = _get_nlp()
    doc = nlp(text.lower().strip())
    return [
        tok.lemma_.lower()
        for tok in doc
        if tok.is_alpha and tok.pos_ in CONTENT_POS
    ]


# ---------------------------------------------------------------------------
# Lexicon / index loading
# ---------------------------------------------------------------------------

def load_mrc_lexicon(csv_path: Path = MRC_CSV) -> set[str]:
    """Return the set of (lowercased) words in the MRC imageability database."""
    df = pd.read_csv(csv_path)
    words = (
        df["Word"]
        .str.lower()
        .str.replace("&", "", regex=False)
        .str.strip()
    )
    return set(words)


def load_concreteness_lexicon(csv_path: Path = CONCRETENESS_CSV) -> set[str]:
    """Return the set of (lowercased) words in the Brysbaert concreteness norms."""
    df = pd.read_csv(csv_path, sep=";")
    return set(df["Word"].str.lower())


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_aspects_index(path: Path = CANONICAL_ASPECTS_JSONL) -> dict[str, list[str]]:
    """Return {argument_id: [aspect, ...]}."""
    index = {}
    for rec in load_jsonl(path):
        index[rec["argument_id"]] = rec.get("canonical_aspects", [])
    return index


def load_prompts_and_args(run_dir: Path) -> list[dict]:
    """Return [{image_id, argument_id, prompt}, ...] from results.jsonl."""
    return [
        {
            "image_id":    rec["image_id"],
            "argument_id": rec["argument_id"],
            "prompt":      rec.get("prompt", ""),
        }
        for rec in load_jsonl(run_dir / "results.jsonl")
    ]


# ---------------------------------------------------------------------------
# Coverage metrics
# ---------------------------------------------------------------------------

def lexicon_coverage(tokens: list[str], word_set: set[str]) -> tuple[int, int]:
    """Return (n_found, n_total) for tokens present in *word_set*."""
    n_found = sum(1 for t in tokens if t in word_set)
    return n_found, len(tokens)


def aspect_lexical_overlap(
    prompt_tokens: list[str],
    aspects: list[str],
) -> tuple[int, int, list[str], list[str]]:
    """Return (n_shared, n_total, shared_tokens, aspect_tokens).

    shared_tokens : prompt content words that also appear as aspect lemmas
    aspect_tokens : all unique content word lemmas across the canonical aspects
    """
    aspect_tokens = set()
    for asp in aspects:
        aspect_tokens.update(tokenize_content_words(asp))

    prompt_set = set(prompt_tokens)
    shared = sorted(prompt_set & aspect_tokens)

    return len(shared), len(prompt_set), shared, sorted(aspect_tokens)


# ---------------------------------------------------------------------------
# Per-run analysis
# ---------------------------------------------------------------------------

def analyze_run(
    run_dir: Path,
    mrc_words: set[str],
    conc_words: set[str],
    aspects_index: dict[str, list[str]],
) -> tuple[list[dict], list[dict]]:
    """Analyze one run.

    Returns
    -------
    run_records : one record per image (detailed)
    arg_summary : one record per argument (aggregated over its 5 images)
    """
    run_name = run_dir.name
    entries = load_prompts_and_args(run_dir)

    # Group by argument so we can de-duplicate baseline prompts.
    by_arg: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        by_arg[e["argument_id"]].append(e)

    run_records = []

    for arg_id, imgs in by_arg.items():
        aspects = aspects_index.get(arg_id, [])
        aspect_tok_set = set()
        for asp in aspects:
            aspect_tok_set.update(tokenize_content_words(asp))

        for img in imgs:
            prompt = img["prompt"]
            tokens = tokenize_content_words(prompt)

            mrc_found, mrc_total = lexicon_coverage(tokens, mrc_words)
            mrc_pct = mrc_found / mrc_total if mrc_total else float("nan")

            conc_found, conc_total = lexicon_coverage(tokens, conc_words)
            conc_pct = conc_found / conc_total if conc_total else float("nan")

            shared = sorted(set(tokens) & aspect_tok_set)
            prompt_unique = sorted(set(tokens) - aspect_tok_set)
            aspect_only  = sorted(aspect_tok_set - set(tokens))

            n_shared = len(shared)
            n_prompt  = len(set(tokens))
            overlap_pct = n_shared / n_prompt if n_prompt else float("nan")

            run_records.append({
                "run":            run_name,
                "argument_id":    arg_id,
                "image_id":       img["image_id"],
                "prompt":         prompt,
                "aspects":        aspects,
                "n_prompt_tokens":      len(tokens),
                "n_prompt_unique":      n_prompt,
                "n_aspect_tokens":      len(aspect_tok_set),
                # MRC imageability coverage
                "mrc_tokens_found": mrc_found,
                "mrc_tokens_total": mrc_total,
                "mrc_coverage_pct": mrc_pct,
                # Brysbaert concreteness coverage
                "conc_tokens_found": conc_found,
                "conc_tokens_total": conc_total,
                "conc_coverage_pct": conc_pct,
                # Lexical overlap with aspect keywords
                "n_shared":           n_shared,
                "overlap_pct":        overlap_pct,
                "shared_tokens":      shared,
                "prompt_only_tokens": prompt_unique,
                "aspect_only_tokens": aspect_only,
            })

    # Aggregate per argument (mean over 5 images, which usually have the same prompt)
    arg_df = pd.DataFrame(run_records)
    arg_agg = (
        arg_df.groupby(["run", "argument_id"])
        .agg(
            n_images=("image_id", "count"),
            mrc_coverage_pct=("mrc_coverage_pct", "mean"),
            conc_coverage_pct=("conc_coverage_pct", "mean"),
            overlap_pct=("overlap_pct", "mean"),
            n_prompt_tokens=("n_prompt_tokens", "mean"),
            n_aspect_tokens=("n_aspect_tokens", "first"),
        )
        .reset_index()
    )

    return run_records, arg_agg.to_dict(orient="records")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_run_summary(all_records: list[dict]) -> None:
    df = pd.DataFrame(all_records)
    print("\n=== Run-level vocabulary coverage summary ===")
    print(
        f"  {'Run':<25}  {'MRC coverage':>14}  {'Conc. coverage':>15}  "
        f"{'Aspect overlap':>15}  {'Prompt tokens':>14}  {'n_images':>9}"
    )
    print("  " + "-" * 96)
    for run, grp in df.groupby("run"):
        print(
            f"  {run:<25}  "
            f"{grp['mrc_coverage_pct'].mean():>13.1%}  "
            f"{grp['conc_coverage_pct'].mean():>14.1%}  "
            f"{grp['overlap_pct'].mean():>14.1%}  "
            f"{grp['n_prompt_tokens'].mean():>13.1f}  "
            f"{len(grp):>9}"
        )


def print_token_frequency_table(all_records: list[dict]) -> None:
    """For each run, show the 20 most common content-word tokens in prompts."""
    df = pd.DataFrame(all_records)
    print("\n=== Top 20 content-word tokens per run ===")
    for run, grp in df.groupby("run"):
        counter: Counter = Counter()
        for row in grp.itertuples():
            counter.update(tokenize_content_words(row.prompt))
        print(f"\n  [{run}]")
        for word, cnt in counter.most_common(20):
            print(f"    {word:<20}  {cnt:>5}")


def print_examples(all_records: list[dict], n: int = N_EXAMPLES) -> None:
    """Print per-argument examples showing shared vs. unique tokens."""
    df = pd.DataFrame(all_records)
    # Use one image per argument per run
    first = df.groupby(["run", "argument_id"]).first().reset_index()

    print(f"\n=== Per-argument token translation examples (n={n} per run) ===")
    for run, grp in first.groupby("run"):
        print(f"\n  [{run}]")
        sample = grp.sample(min(n, len(grp)), random_state=42)
        for _, row in sample.iterrows():
            print(f"\n    argument : {row['argument_id']}")
            print(f"    aspects  : {row['aspects']}")
            print(f"    prompt   : {row['prompt'][:200]}")
            print(f"    shared   : {row['shared_tokens']}")
            print(f"    prompt-only (visual vocabulary) : {row['prompt_only_tokens'][:15]}")
            print(f"    aspect-only (not in prompt)     : {row['aspect_only_tokens']}")
            print(f"    MRC coverage: {row['mrc_coverage_pct']:.1%}   "
                  f"Aspect overlap: {row['overlap_pct']:.1%}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading MRC imageability lexicon...")
    mrc_words = load_mrc_lexicon()
    print(f"  {len(mrc_words)} entries in MRC lexicon")

    print("Loading Brysbaert concreteness lexicon...")
    conc_words = load_concreteness_lexicon()
    print(f"  {len(conc_words)} entries in concreteness lexicon")

    print("Loading canonical aspects...")
    aspects_index = load_aspects_index()
    print(f"  {len(aspects_index)} arguments")

    run_dirs = sorted(d for d in RUNS_ROOT.iterdir() if d.is_dir())
    if not run_dirs:
        print(f"No run directories found in {RUNS_ROOT}", file=sys.stderr)
        sys.exit(1)

    all_records: list[dict] = []
    all_arg_summaries: list[dict] = []

    for run_dir in run_dirs:
        print(f"\nAnalyzing run: {run_dir.name}")
        records, arg_summaries = analyze_run(run_dir, mrc_words, conc_words, aspects_index)
        all_records.extend(records)
        all_arg_summaries.extend(arg_summaries)
        print(f"  {len(records)} images processed")

    # -------------------------------------------------------------------------
    # Print summaries
    # -------------------------------------------------------------------------
    print_run_summary(all_records)
    print_token_frequency_table(all_records)
    print_examples(all_records)

    # -------------------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Flat per-image CSV (drop list columns for CSV compatibility)
    csv_cols = [
        "run", "argument_id", "image_id", "prompt",
        "n_prompt_tokens", "n_prompt_unique", "n_aspect_tokens",
        "mrc_tokens_found", "mrc_tokens_total", "mrc_coverage_pct",
        "conc_tokens_found", "conc_tokens_total", "conc_coverage_pct",
        "n_shared", "overlap_pct",
    ]
    df_flat = pd.DataFrame(all_records)[csv_cols]
    img_csv = OUTPUT_DIR / "vocab_overlap.csv"
    df_flat.to_csv(img_csv, index=False)
    print(f"\nSaved: {img_csv}")

    # Per-argument summary CSV
    arg_csv = OUTPUT_DIR / "vocab_overlap_args.csv"
    pd.DataFrame(all_arg_summaries).to_csv(arg_csv, index=False)
    print(f"Saved: {arg_csv}")

    # Run-level summary printed to stdout and saved
    df_run = df_flat.groupby("run").agg(
        n_images=("image_id", "count"),
        mrc_coverage_mean=("mrc_coverage_pct", "mean"),
        mrc_coverage_std=("mrc_coverage_pct", "std"),
        conc_coverage_mean=("conc_coverage_pct", "mean"),
        conc_coverage_std=("conc_coverage_pct", "std"),
        aspect_overlap_mean=("overlap_pct", "mean"),
        aspect_overlap_std=("overlap_pct", "std"),
        prompt_tokens_mean=("n_prompt_tokens", "mean"),
    ).reset_index()

    run_csv = OUTPUT_DIR / "vocab_overlap_run_summary.csv"
    df_run.to_csv(run_csv, index=False)
    print(f"Saved: {run_csv}")
    print("\nRun-level summary:")
    print(df_run.to_string(index=False))


if __name__ == "__main__":
    main()
