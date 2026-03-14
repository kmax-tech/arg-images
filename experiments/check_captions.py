"""
Check caption JSONL files for completeness.

For each run in data/runs-submitted, verifies:
  1. Every entry has exactly 5 non-None captions
  2. All image IDs from results.jsonl are present in the captions file
  3. When multiple files are checked, all files have the same image IDs per run

Usage:
    python experiments/check_captions.py
"""

import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Settings — edit these instead of using CLI arguments
# ---------------------------------------------------------------------------
RUNS_ROOT = Path("data/runs-submitted")
CAPTION_FILES = [
    "captions_llava_describe-03.jsonl",
]
EXPECTED_CAPTIONS = 5


def check_run(run_dir: Path, caption_filename: str, label: str = "") -> tuple[bool, set[str] | None]:
    """Returns (ok, set_of_image_ids) — image_ids is None if file missing/skipped."""
    prefix = f"  [{label}]" if label else " "
    caption_path = run_dir / caption_filename
    results_path = run_dir / "results.jsonl"

    if not results_path.exists():
        print(f"{prefix} SKIP {run_dir.name}: no results.jsonl")
        return True, None
    if not caption_path.exists():
        print(f"{prefix} FAIL {run_dir.name}: {caption_filename} not found")
        return False, None

    # Load expected image IDs from results.jsonl
    with open(results_path) as f:
        expected_ids = {json.loads(line)["image_id"] for line in f if line.strip()}

    # Load caption records
    captions: dict[str, list] = {}
    duplicates = []
    with open(caption_path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            iid = rec["image_id"]
            if iid in captions:
                duplicates.append((lineno, iid))
            captions[iid] = rec.get("captions", [])

    ok = True

    # Check duplicates
    if duplicates:
        print(f"{prefix} WARN {run_dir.name}: {len(duplicates)} duplicate image IDs")
        for lineno, iid in duplicates[:5]:
            print(f"{prefix}      line {lineno}: {iid}")
        ok = False

    # Check caption counts and None values
    bad_count = []
    has_none = []
    for iid, caps in captions.items():
        non_none = [c for c in caps if c is not None]
        if len(caps) != EXPECTED_CAPTIONS:
            bad_count.append((iid, len(caps)))
        elif len(non_none) != EXPECTED_CAPTIONS:
            has_none.append((iid, EXPECTED_CAPTIONS - len(non_none)))

    if bad_count:
        print(f"{prefix} FAIL {run_dir.name}: {len(bad_count)} entries with wrong caption count")
        for iid, n in bad_count[:5]:
            print(f"{prefix}      {iid}: {n} captions (expected {EXPECTED_CAPTIONS})")
        ok = False

    if has_none:
        print(f"{prefix} FAIL {run_dir.name}: {len(has_none)} entries with None captions")
        for iid, n_none in has_none[:5]:
            print(f"{prefix}      {iid}: {n_none} None value(s)")
        ok = False

    # Check coverage
    missing = expected_ids - set(captions.keys())
    extra = set(captions.keys()) - expected_ids
    if missing:
        print(f"{prefix} FAIL {run_dir.name}: {len(missing)} image IDs missing from captions")
        for iid in sorted(missing)[:5]:
            print(f"{prefix}      missing: {iid}")
        ok = False
    if extra:
        print(f"{prefix} WARN {run_dir.name}: {len(extra)} image IDs in captions but not in results.jsonl")
        ok = False

    if ok:
        print(f"{prefix} OK   {run_dir.name}: {len(captions)} images, all with {EXPECTED_CAPTIONS} captions")

    return ok, set(captions.keys())


def main() -> None:
    run_dirs = sorted(d for d in RUNS_ROOT.iterdir() if d.is_dir())
    if not run_dirs:
        print(f"No run directories found in {RUNS_ROOT}", file=sys.stderr)
        sys.exit(1)

    all_ok = True
    # ids_per_run[run_name][caption_file] = set of image IDs
    ids_per_run: dict[str, dict[str, set[str]]] = {}

    for caption_file in CAPTION_FILES:
        print(f"=== {caption_file} ({len(run_dirs)} runs) ===\n")
        for d in run_dirs:
            label = caption_file if len(CAPTION_FILES) > 1 else ""
            ok, image_ids = check_run(d, caption_file, label=label)
            if not ok:
                all_ok = False
            if image_ids is not None:
                ids_per_run.setdefault(d.name, {})[caption_file] = image_ids
        print()

    # Cross-file consistency: check that all files have the same image IDs per run
    if len(CAPTION_FILES) > 1:
        print("=== Cross-file consistency ===\n")
        cross_ok = True
        for run_name, file_ids in sorted(ids_per_run.items()):
            if len(file_ids) < 2:
                continue
            files = list(file_ids.keys())
            reference_file = files[0]
            reference_ids = file_ids[reference_file]
            for other_file in files[1:]:
                other_ids = file_ids[other_file]
                only_in_ref = reference_ids - other_ids
                only_in_other = other_ids - reference_ids
                if only_in_ref or only_in_other:
                    cross_ok = False
                    all_ok = False
                    print(f"  FAIL {run_name}: ID mismatch between {reference_file} and {other_file}")
                    if only_in_ref:
                        print(f"       {len(only_in_ref)} IDs only in {reference_file}")
                        for iid in sorted(only_in_ref)[:5]:
                            print(f"         {iid}")
                    if only_in_other:
                        print(f"       {len(only_in_other)} IDs only in {other_file}")
                        for iid in sorted(only_in_other)[:5]:
                            print(f"         {iid}")
        if cross_ok:
            print("  OK   All files have the same image IDs per run.")
        print()

    if all_ok:
        print("All runs passed.")
    else:
        print("Some runs have issues.")
        sys.exit(1)


if __name__ == "__main__":
    main()
