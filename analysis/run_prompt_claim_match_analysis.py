#!/usr/bin/env python3
"""Analyze whether run prompts match canonical claims by argument_id.

Default usage checks:
  - data/runs-submitted/imagebaseline1.0/results.jsonl
  - data/runs-submitted/imagebaseline3.5/results.jsonl
against:
  - data/canonical/arguments_canonical.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CANONICAL = Path("data/canonical/arguments_canonical.jsonl")
DEFAULT_RUN_FILES = [
    Path("data/runs-submitted/imagebaseline1.0/results.jsonl"),
    Path("data/runs-submitted/imagebaseline3.5/results.jsonl"),
]


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    # Keep contractions equivalent: don't == dont, can’t == cant.
    text = text.replace("'", "").replace("’", "").replace("`", "")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{i}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected object in {path}:{i}, got {type(obj).__name__}")
            rows.append(obj)
    return rows


def load_canonical_claims(path: Path) -> dict[str, str]:
    claims: dict[str, str] = {}
    for row in load_jsonl(path):
        arg_id = str(row.get("argument_id", "")).strip()
        claim = str(row.get("claim", "")).strip()
        if arg_id:
            claims[arg_id] = claim
    return claims


@dataclass
class MismatchCase:
    argument_id: str
    claim: str
    prompt: str
    rows_count: int
    normalized_equal: bool


@dataclass
class RunStats:
    run_file: Path
    total_rows: int
    rows_with_argument_id: int
    rows_with_prompt: int
    rows_with_known_argument: int
    row_matches: int
    row_mismatches: int
    unknown_argument_rows: int
    missing_prompt_rows: int
    unique_arguments_in_run: int
    unique_arguments_known: int
    unique_arguments_all_matched: int
    unique_arguments_with_any_mismatch: int
    unique_mismatch_cases: list[MismatchCase]


def analyze_run(run_file: Path, canonical_claims: dict[str, str]) -> RunStats:
    rows = load_jsonl(run_file)

    total_rows = len(rows)
    rows_with_argument_id = 0
    rows_with_prompt = 0
    rows_with_known_argument = 0
    row_matches = 0
    row_mismatches = 0
    unknown_argument_rows = 0
    missing_prompt_rows = 0

    arg_to_all_rows_match: dict[str, bool] = defaultdict(lambda: True)
    arg_seen_known: set[str] = set()
    arg_seen_any: set[str] = set()

    mismatch_counter: dict[tuple[str, str, str, bool], int] = defaultdict(int)

    for row in rows:
        arg_id = str(row.get("argument_id", "")).strip()
        prompt = str(row.get("prompt", "")).strip()

        if arg_id:
            rows_with_argument_id += 1
            arg_seen_any.add(arg_id)
        if prompt:
            rows_with_prompt += 1

        if not arg_id:
            continue

        claim = canonical_claims.get(arg_id)
        if claim is None:
            unknown_argument_rows += 1
            continue

        rows_with_known_argument += 1
        arg_seen_known.add(arg_id)

        if not prompt:
            missing_prompt_rows += 1
            row_mismatches += 1
            arg_to_all_rows_match[arg_id] = False
            mismatch_counter[(arg_id, claim, prompt, False)] += 1
            continue

        is_equal = normalize_text(prompt) == normalize_text(claim)
        if is_equal:
            row_matches += 1
        else:
            row_mismatches += 1
            arg_to_all_rows_match[arg_id] = False
            mismatch_counter[(arg_id, claim, prompt, is_equal)] += 1

    unique_arguments_known = len(arg_seen_known)
    unique_arguments_all_matched = sum(1 for arg_id in arg_seen_known if arg_to_all_rows_match[arg_id])
    unique_arguments_with_any_mismatch = unique_arguments_known - unique_arguments_all_matched

    unique_mismatch_cases = [
        MismatchCase(
            argument_id=arg_id,
            claim=claim,
            prompt=prompt,
            rows_count=count,
            normalized_equal=normalized_equal,
        )
        for (arg_id, claim, prompt, normalized_equal), count in sorted(
            mismatch_counter.items(),
            key=lambda x: (-x[1], x[0][0], x[0][2]),
        )
    ]

    return RunStats(
        run_file=run_file,
        total_rows=total_rows,
        rows_with_argument_id=rows_with_argument_id,
        rows_with_prompt=rows_with_prompt,
        rows_with_known_argument=rows_with_known_argument,
        row_matches=row_matches,
        row_mismatches=row_mismatches,
        unknown_argument_rows=unknown_argument_rows,
        missing_prompt_rows=missing_prompt_rows,
        unique_arguments_in_run=len(arg_seen_any),
        unique_arguments_known=unique_arguments_known,
        unique_arguments_all_matched=unique_arguments_all_matched,
        unique_arguments_with_any_mismatch=unique_arguments_with_any_mismatch,
        unique_mismatch_cases=unique_mismatch_cases,
    )


def pct(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{(100.0 * numerator / denominator):.2f}%"


def print_stats(stats: RunStats, *, max_cases: int) -> None:
    print("=" * 100)
    print(f"Run file: {stats.run_file}")
    print("-" * 100)
    print(f"Total rows:                              {stats.total_rows}")
    print(f"Rows with argument_id:                   {stats.rows_with_argument_id}")
    print(f"Rows with prompt:                        {stats.rows_with_prompt}")
    print(f"Rows with known argument_id:             {stats.rows_with_known_argument}")
    print(
        "Row prompt==claim matches:               "
        f"{stats.row_matches} ({pct(stats.row_matches, stats.rows_with_known_argument)})"
    )
    print(
        "Row mismatches:                          "
        f"{stats.row_mismatches} ({pct(stats.row_mismatches, stats.rows_with_known_argument)})"
    )
    print(f"Rows with unknown argument_id:           {stats.unknown_argument_rows}")
    print(f"Rows with missing prompt:                {stats.missing_prompt_rows}")
    print("")
    print(f"Unique argument_ids in run:              {stats.unique_arguments_in_run}")
    print(f"Unique known argument_ids:               {stats.unique_arguments_known}")
    print(
        "Unique arguments with all rows matched:  "
        f"{stats.unique_arguments_all_matched} "
        f"({pct(stats.unique_arguments_all_matched, stats.unique_arguments_known)})"
    )
    print(
        "Unique arguments with any mismatch:      "
        f"{stats.unique_arguments_with_any_mismatch} "
        f"({pct(stats.unique_arguments_with_any_mismatch, stats.unique_arguments_known)})"
    )
    print("")

    total_cases = len(stats.unique_mismatch_cases)
    shown = stats.unique_mismatch_cases[:max_cases]
    print(f"Mismatch cases (unique claim/prompt pairs): showing {len(shown)} of {total_cases}")
    for i, case in enumerate(shown, start=1):
        print(f"{i}. argument_id={case.argument_id} rows={case.rows_count}")
        print(f"   claim : {case.claim}")
        print(f"   prompt: {case.prompt}")
    print("")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare run prompts to canonical claims by argument_id."
    )
    parser.add_argument(
        "--canonical",
        type=Path,
        default=DEFAULT_CANONICAL,
        help=f"Path to canonical arguments JSONL (default: {DEFAULT_CANONICAL})",
    )
    parser.add_argument(
        "--run-files",
        nargs="+",
        type=Path,
        default=DEFAULT_RUN_FILES,
        help="One or more run results.jsonl files.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=25,
        help="Max mismatch cases to print per run file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    canonical_claims = load_canonical_claims(args.canonical)
    if not canonical_claims:
        raise ValueError(f"No canonical claims loaded from: {args.canonical}")

    print(f"Loaded canonical claims: {len(canonical_claims)} from {args.canonical}")
    print("")

    for run_file in args.run_files:
        if not run_file.exists():
            print("=" * 100)
            print(f"Run file not found: {run_file}")
            print("")
            continue
        stats = analyze_run(run_file, canonical_claims)
        print_stats(stats, max_cases=args.max_cases)


if __name__ == "__main__":
    main()
