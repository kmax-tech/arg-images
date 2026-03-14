"""
Submit OpenAI Batch API jobs to caption images from data/runs-submitted.

For each run directory, reads results.jsonl, builds 5 caption requests per
image, submits one batch per run, and saves batch metadata to
data/runs-submitted/batch_ids.json.

Image input mode (set IMAGE_MODE below):
  "base64" — encode local JPEG files and embed them in the request.
             Works offline; larger batch files.
  "url"    — pass a URL per image. Set IMAGE_BASE_URL to the base URL
             where images are served (e.g. "https://example.com/images").
             The image filename is appended automatically.
             Smaller batch files; images must be publicly accessible.

Usage:
    python experiments/run_image_captioning_batch_submit.py
"""

import base64
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
RUNS_ROOT = Path("data/runs-submitted")
BATCH_IDS_FILE = RUNS_ROOT / "batch_ids.json"
MODEL = "gpt-4o-mini"
CAPTIONS_PER_IMAGE = 5

# "base64" or "url"
IMAGE_MODE = "base64"

# Only used when IMAGE_MODE = "url".
# Final URL will be: IMAGE_BASE_URL/<run_name>/<image_id>
# e.g. "https://example.com/runs-submitted"
IMAGE_BASE_URL = "https://example.com/runs-submitted"

CAPTION_PROMPT = (
    "Describe the content of this image in one to three sentences. "
    "Focus on the main subjects, actions, setting, and overall mood. "
    "Be objective and specific."
)

RUN_DIRS = [d for d in sorted(RUNS_ROOT.iterdir()) if d.is_dir()]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def encode_image(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def image_url_content(run_name: str, image_path: Path) -> dict:
    """Return the image_url content block depending on IMAGE_MODE."""
    if IMAGE_MODE == "base64":
        b64 = encode_image(image_path)
        url = f"data:image/jpeg;base64,{b64}"
    elif IMAGE_MODE == "url":
        url = f"{IMAGE_BASE_URL.rstrip('/')}/{run_name}/{image_path.name}"
    else:
        raise ValueError(f"Unknown IMAGE_MODE: {IMAGE_MODE!r}. Use 'base64' or 'url'.")

    return {"type": "image_url", "image_url": {"url": url, "detail": "low"}}


def build_batch_requests(run_dir: Path) -> list[dict]:
    """Build one batch request line per (image, caption_index) pair."""
    results_path = run_dir / "results.jsonl"
    image_dir = run_dir / "image"
    requests = []

    with open(results_path) as f:
        records = [json.loads(line) for line in f if line.strip()]

    for record in records:
        image_path = image_dir / record["image_id"]
        if IMAGE_MODE == "base64" and not image_path.exists():
            print(f"  WARNING: image not found: {image_path}", file=sys.stderr)
            continue

        img_content = image_url_content(run_dir.name, image_path)

        for caption_idx in range(CAPTIONS_PER_IMAGE):
            custom_id = f"{run_dir.name}__{record['image_id']}__{caption_idx}"
            requests.append({
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": CAPTION_PROMPT},
                                img_content,
                            ],
                        }
                    ],
                    "max_tokens": 256,
                },
            })

    return requests


def submit_batch(client: OpenAI, requests: list[dict], run_name: str) -> dict:
    """Write requests to a temp JSONL file, upload it, and submit the batch."""
    tmp_file = RUNS_ROOT / f"_batch_input_{run_name}.jsonl"
    with open(tmp_file, "w") as f:
        for req in requests:
            f.write(json.dumps(req) + "\n")

    print(f"  Uploading {len(requests)} requests ({tmp_file.stat().st_size / 1e6:.1f} MB)...")
    with open(tmp_file, "rb") as f:
        upload = client.files.create(file=f, purpose="batch")

    batch = client.batches.create(
        input_file_id=upload.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"run": run_name},
    )

    tmp_file.unlink()  # clean up temp file
    return {"run": run_name, "batch_id": batch.id, "file_id": upload.id, "status": batch.status}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    client = OpenAI()

    # Load existing batch IDs to avoid re-submitting
    if BATCH_IDS_FILE.exists():
        with open(BATCH_IDS_FILE) as f:
            existing = json.load(f)
        existing_runs = {entry["run"] for entry in existing}
    else:
        existing = []
        existing_runs = set()

    new_entries = []

    for run_dir in RUN_DIRS:
        run_name = run_dir.name
        if run_name in existing_runs:
            print(f"[{run_name}] Already submitted — skipping.")
            continue

        print(f"[{run_name}] Building batch requests...")
        requests = build_batch_requests(run_dir)
        if not requests:
            print(f"[{run_name}] No requests — skipping.")
            continue

        print(f"[{run_name}] Submitting {len(requests)} requests to OpenAI Batch API...")
        entry = submit_batch(client, requests, run_name)
        new_entries.append(entry)
        print(f"[{run_name}] batch_id={entry['batch_id']}  status={entry['status']}")

    all_entries = existing + new_entries
    with open(BATCH_IDS_FILE, "w") as f:
        json.dump(all_entries, f, indent=2)

    print(f"\nSaved batch metadata to {BATCH_IDS_FILE}")
    if new_entries:
        print("Submitted batches:")
        for e in new_entries:
            print(f"  {e['run']}: {e['batch_id']}")
    else:
        print("No new batches submitted.")


if __name__ == "__main__":
    main()
