"""
Generate 5 image captions per image using LLaVA (via Ollama) for every run
in data/runs-submitted.

Results are saved to:
    data/runs-submitted/<run>/captions_llava.jsonl

Each line:
    {"image_id": "1-1-1.jpg", "argument_id": "1-1", "captions": ["...", ..., "..."]}

The format is identical to captions.jsonl produced by the GPT-4o-mini batch
pipeline, so the same downstream analysis can consume either file.

Requirements:
    - Ollama running with llava pulled (env OLLAMA_SERVER, e.g. http://localhost:11434)

Usage:
    OLLAMA_SERVER=http://localhost:11434 python experiments/run_image_captioning_llava.py
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv
from src.models.backends.ollama_backend import OllamaBackend
from src.utils.image_utils import load_image_as_base64
load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))



# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
RUNS_ROOT = Path("data/runs-submitted")
OLLAMA_MODEL = "llava"
CAPTIONS_PER_IMAGE = 5

# If True, images that were previously saved but have all-None captions will be
# retried (removed from the done set and reprocessed).
RETRY_FAILED = True

# Select which prompt style to use.  Each key produces its own output file:
#   captions_llava_<key>.jsonl   (key "default" → captions_llava.jsonl)
PROMPT_KEY = "describe-03"

CAPTION_PROMPTS: dict[str, str] = {
    "default": (
        "Describe the content of this image in one to three sentences. "
        "Focus on the main subjects, actions, setting, and overall mood. "
        "Be objective and specific."
    ),
    "aspect_focused": (
        "Describe this image in 5-7 detailed sentences. "
        "Focus on the aspects and concepts the image represents, "
    ),
    "describe-03": (
        "Describe this image in 5-7 detailed sentences. "
    ),
}

assert PROMPT_KEY in CAPTION_PROMPTS, f"Unknown PROMPT_KEY {PROMPT_KEY!r}. Choose from: {list(CAPTION_PROMPTS)}"

CAPTION_PROMPT = CAPTION_PROMPTS[PROMPT_KEY]
OUTPUT_FILENAME = "captions_llava.jsonl" if PROMPT_KEY == "default" else f"captions_llava_{PROMPT_KEY}.jsonl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_results(run_dir: Path) -> list[dict]:
    with open(run_dir / "results.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def caption_image(backend: OllamaBackend, img_b64: str, mime: str) -> str:
    return backend.generate_with_image(
        prompt=CAPTION_PROMPT,
        image_b64=img_b64,
        mime_type=mime,
    ).strip()


def process_run(run_dir: Path, backend: OllamaBackend) -> None:
    out_path = run_dir / OUTPUT_FILENAME

    # Load already-completed image IDs for mid-run resume.
    # Keep only valid records; drop entries with any None caption
    # when RETRY_FAILED is enabled so they get reprocessed.
    done: set[str] = set()
    failed: set[str] = set()
    existing_records: dict[str, str] = {}  # image_id -> json line
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                image_id = rec["image_id"]
                has_none = any(c is None for c in rec.get("captions", []))
                if RETRY_FAILED and has_none:
                    failed.add(image_id)
                else:
                    existing_records[image_id] = line.strip()
                    done.add(image_id)
        # Rewrite file with only valid records (removes failed/duplicate entries)
        with open(out_path, "w") as f:
            for json_line in existing_records.values():
                f.write(json_line + "\n")
        if done:
            print(f"  [{run_dir.name}] Resuming — {len(done)} images already done.")
        if failed:
            print(f"  [{run_dir.name}] Retrying {len(failed)} previously failed images.")

    records = load_results(run_dir)
    remaining = [r for r in records if r["image_id"] not in done]

    if not remaining:
        print(f"  [{run_dir.name}] All images done — skipping.")
        return

    image_dir = run_dir / "image"
    n_not_found = 0
    n_load_error = 0
    n_captioned = 0
    write_lock = threading.Lock()
    completed_count = len(done)

    def process_image(rec: dict) -> dict | None:
        image_id = rec["image_id"]
        stem = Path(image_id).stem
        argument_id = "-".join(stem.split("-")[:2])
        image_path = image_dir / image_id

        if not image_path.exists():
            print(f"  [{run_dir.name}] WARNING: image not found: {image_path}", file=sys.stderr)
            return {"_error": "not_found", "image_id": image_id}

        try:
            img_b64, mime = load_image_as_base64(image_path)
        except Exception as e:
            print(f"  [{run_dir.name}] WARNING: could not load image {image_path}: {e}", file=sys.stderr)
            return {"_error": "load_error", "image_id": image_id}

        MAX_RETRIES = 3
        captions = []
        for caption_idx in range(CAPTIONS_PER_IMAGE):
            cap = None
            for attempt in range(MAX_RETRIES):
                try:
                    cap = caption_image(backend, img_b64, mime) or None
                except Exception as e:
                    print(f"  [{run_dir.name}] ERROR {image_id} caption {caption_idx} attempt {attempt + 1}: {e}", file=sys.stderr)
                if cap is not None:
                    break
                if attempt < MAX_RETRIES - 1:
                    print(f"  [{run_dir.name}] WARNING {image_id} caption {caption_idx}: empty response, retrying ({attempt + 2}/{MAX_RETRIES})...", file=sys.stderr)
            else:
                print(f"  [{run_dir.name}] WARNING {image_id} caption {caption_idx}: all {MAX_RETRIES} attempts failed", file=sys.stderr)
            captions.append(cap)

        return {"image_id": image_id, "argument_id": argument_id, "captions": captions}

    # Number of parallel workers = number of Ollama servers
    max_workers = max(1, backend.max_safe_workers or 1)
    print(f"  [{run_dir.name}] Using {max_workers} parallel worker(s) ({len(backend.server_urls)} server(s))")

    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_image, rec): rec for rec in remaining}
        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue
            error = result.get("_error")
            if error == "not_found":
                n_not_found += 1
            elif error == "load_error":
                n_load_error += 1
            else:
                with write_lock:
                    f.write(json.dumps(result) + "\n")
                    f.flush()
                    n_captioned += 1
                    completed_count += 1
                    if completed_count % 50 == 0:
                        print(f"  [{run_dir.name}] {completed_count}/{len(records)} images done")

    print(f"  [{run_dir.name}] Complete → {out_path}")
    print(f"  [{run_dir.name}] captioned={n_captioned}  not_found={n_not_found}  load_error={n_load_error}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    run_dirs = sorted(d for d in RUNS_ROOT.iterdir() if d.is_dir())
    if not run_dirs:
        print(f"No run directories found in {RUNS_ROOT}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading LLaVA backend (model={OLLAMA_MODEL})...")
    backend = OllamaBackend(model_name=OLLAMA_MODEL, temperature=0.3)

    for run_dir in run_dirs:
        print(f"\nProcessing run: {run_dir.name}")
        process_run(run_dir, backend)

    print("\nDone.")


if __name__ == "__main__":
    main()
