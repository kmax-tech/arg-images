"""
Retrieve completed OpenAI Batch API jobs and write caption artifacts.

Reads batch metadata from data/runs-submitted/batch_ids.json, polls each
batch for completion, downloads results, and writes per-run artifacts:

    data/runs-submitted/<run>/captions.jsonl

Each line in captions.jsonl:
    {
        "image_id": "1-1-1.jpg",
        "argument_id": "1-1",
        "captions": ["caption 0", "caption 1", ..., "caption 4"]
    }

Usage:
    # Check status and download whatever is ready:
    python experiments/run_image_captioning_batch_retrieve.py

    # Block until all batches complete (poll every 60 s):
    python experiments/run_image_captioning_batch_retrieve.py --wait
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
RUNS_ROOT = Path("data/runs-submitted")
BATCH_IDS_FILE = RUNS_ROOT / "batch_ids.json"
POLL_INTERVAL = 60  # seconds between status checks when --wait is used
TERMINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_batch_metadata() -> list[dict]:
    if not BATCH_IDS_FILE.exists():
        print(f"ERROR: {BATCH_IDS_FILE} not found. Run the submit script first.", file=sys.stderr)
        sys.exit(1)
    with open(BATCH_IDS_FILE) as f:
        return json.load(f)


def fetch_batch_results(client: OpenAI, batch_id: str) -> list[dict]:
    """Download and parse the output file for a completed batch."""
    batch = client.batches.retrieve(batch_id)
    if not batch.output_file_id:
        return []
    content = client.files.content(batch.output_file_id).text
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def parse_results_into_captions(raw_results: list[dict]) -> dict[str, dict]:
    """
    Group results by image_id and collect captions in order.

    Returns:
        {image_id: {"argument_id": str, "captions": [str, ...]}}
    """
    # custom_id format: <run_name>__<image_id>__<caption_idx>
    grouped: dict[str, dict] = defaultdict(lambda: {"argument_id": None, "captions": {}})

    for result in raw_results:
        custom_id = result["custom_id"]
        parts = custom_id.split("__")
        if len(parts) != 3:
            print(f"WARNING: unexpected custom_id format: {custom_id}", file=sys.stderr)
            continue

        _run_name, image_id, caption_idx_str = parts
        caption_idx = int(caption_idx_str)

        # Extract argument_id from image filename (e.g. "1-1-3.jpg" -> "1-1")
        stem = Path(image_id).stem  # "1-1-3"
        argument_id = "-".join(stem.split("-")[:2])  # "1-1"

        entry = grouped[image_id]
        entry["argument_id"] = argument_id

        # Extract the generated caption text
        try:
            caption_text = result["response"]["body"]["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            error = result.get("error") or result.get("response", {})
            print(f"WARNING: no caption for {custom_id}: {error}", file=sys.stderr)
            caption_text = None

        entry["captions"][caption_idx] = caption_text

    # Flatten captions dict -> ordered list
    output = {}
    for image_id, data in grouped.items():
        max_idx = max(data["captions"].keys()) if data["captions"] else -1
        captions_list = [data["captions"].get(i) for i in range(max_idx + 1)]
        output[image_id] = {
            "argument_id": data["argument_id"],
            "captions": captions_list,
        }

    return output


def write_captions_artifact(run_name: str, captions_by_image: dict[str, dict]) -> Path:
    out_path = RUNS_ROOT / run_name / "captions.jsonl"
    with open(out_path, "w") as f:
        for image_id, data in sorted(captions_by_image.items()):
            record = {
                "image_id": image_id,
                "argument_id": data["argument_id"],
                "captions": data["captions"],
            }
            f.write(json.dumps(record) + "\n")
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wait", action="store_true", help="Poll until all batches reach a terminal status.")
    args = parser.parse_args()

    client = OpenAI()
    metadata = load_batch_metadata()

    pending = {entry["run"]: entry["batch_id"] for entry in metadata}
    already_done = set()

    # Skip runs that already have a captions artifact
    for run_name in list(pending):
        out_path = RUNS_ROOT / run_name / "captions.jsonl"
        if out_path.exists():
            print(f"[{run_name}] captions.jsonl already exists — skipping.")
            already_done.add(run_name)
            del pending[run_name]

    if not pending:
        print("All runs already have caption artifacts.")
        return

    while True:
        completed_this_round = []

        for run_name, batch_id in list(pending.items()):
            batch = client.batches.retrieve(batch_id)
            status = batch.status
            counts = batch.request_counts
            print(
                f"[{run_name}] {batch_id}  status={status}  "
                f"completed={counts.completed}/{counts.total}  failed={counts.failed}"
            )

            if status == "completed":
                print(f"[{run_name}] Downloading results...")
                raw_results = fetch_batch_results(client, batch_id)
                captions = parse_results_into_captions(raw_results)
                out_path = write_captions_artifact(run_name, captions)
                print(f"[{run_name}] Wrote {len(captions)} image records to {out_path}")
                completed_this_round.append(run_name)

            elif status in TERMINAL_STATUSES:
                print(f"[{run_name}] Batch ended with status={status} — no artifact written.")
                completed_this_round.append(run_name)

        for run_name in completed_this_round:
            del pending[run_name]

        if not pending:
            print("\nAll batches processed.")
            break

        if not args.wait:
            remaining = list(pending.keys())
            print(f"\nStill pending: {remaining}")
            print("Re-run with --wait to poll, or run again tomorrow.")
            break

        print(f"\nWaiting {POLL_INTERVAL}s before next check... (Ctrl+C to stop)\n")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
