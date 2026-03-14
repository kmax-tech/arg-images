import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from tqdm import tqdm
from typing import Tuple, Any

from src.stages.base import PipelineStage
from src.pipeline.registry import register_stage
from src.utils.data_utils import get_field
from src.utils.image_utils import save_base64_image
from src.utils.stage_utils import get_item_id
from src.utils.image_cache import ImageCache


@register_stage("image_generation")
class ImageGenerationStage(PipelineStage):
    """
    Generates N images per argument and writes output in the Touché submitted-run format:

      <stage_dir>/
        image/
          <argument_id>-1.jpg
          <argument_id>-2.jpg
          ...
        results.jsonl
        prompt_sample.txt

    results.jsonl records match the format of data/runs-submitted/*:
      {argument_id, method, prompt, image_id, rank, tag}

    config_override keys:
      input_field   str   Field to use as the image generation prompt (default: "claim")
      num_images    int   Number of image variants per argument (default: 5)
      method        str   Value for results.jsonl "method" field (default: "generation")
      tag           str   Value for results.jsonl "tag" field (default: "")
      image_ext     str   Image file extension incl. dot (default: ".jpg")
      cache_dir     str   Directory for image cache (default: "data/cache/image")
      use_cache     bool  Enable resume-capable image cache (default: True)
      fail_fast     bool  Raise on missing/empty input field (default: True)
      max_workers   int   Parallel argument workers; capped by backend.max_safe_workers (default: 1)
    """

    def run(
        self,
        model: Any,
        data: Any,
        cfg: Any,
        artifacts: dict,
        stage_cfg: Any,
    ) -> Tuple[dict, dict, Any]:

        if not data:
            return {}, {}, []

        # 1. Config
        co = (stage_cfg.config_override or {}) if stage_cfg else {}
        input_field = co.get("input_field", "claim")
        num_images  = int(co.get("num_images", 5))
        method      = co.get("method", "generation")
        tag         = co.get("tag", "")
        image_ext   = co.get("image_ext", ".jpg")
        cache_dir   = co.get("cache_dir", "data/cache/image")
        use_cache   = bool(co.get("use_cache", True))
        fail_fast   = bool(co.get("fail_fast", True))
        requested_workers = int(co.get("max_workers", 1))

        # 2. Output paths — mirror submitted-run layout inside the stage dir
        stage_dir = Path(artifacts.get("_stage_dir") or cfg.output_dir)
        image_dir = stage_dir / "image"
        image_dir.mkdir(parents=True, exist_ok=True)
        results_path = stage_dir / "results.jsonl"

        # 3. Cache + model info
        cache = ImageCache(cache_dir) if use_cache else None
        model_name = getattr(getattr(model, "backend", None), "model_name", "") or ""
        image_size = getattr(getattr(model, "model_cfg", None), "image_size", "") or ""
        prompt_nbr = int(getattr(getattr(cfg, "meta", None), "prompt_nbr", 1) or 1)

        # 4. Resolve max_workers (respect backend rate-limit cap)
        backend_cap = getattr(getattr(model, "backend", None), "max_safe_workers", None)
        max_workers = (
            min(requested_workers, backend_cap)
            if backend_cap is not None
            else requested_workers
        )

        print(f"[ImageGeneration] input_field={input_field} | num_images={num_images} | ext={image_ext}")
        print(f"[ImageGeneration] cache={'on' if cache else 'off'} | cache_dir={cache_dir}")
        print(f"[ImageGeneration] image_dir={image_dir}")
        print(f"[ImageGeneration] workers={max_workers}" + (f" (capped from {requested_workers})" if backend_cap and requested_workers > backend_cap else ""))

        if not hasattr(model, "generate"):
            raise AttributeError(
                f"Model {type(model).__name__} does not implement generate(). "
                "Use an image_generation model (e.g. openai_image backend)."
            )

        # 5. Worker: processes all ranks for a single argument
        def process_argument(i: int, item: dict) -> dict:
            """Returns a result bundle for one argument; raises on fail_fast."""
            item_id     = get_item_id(item, i)
            argument_id = item.get("argument_id", item_id)

            prompt = get_field(item, input_field)
            if not prompt:
                msg = f"[ImageGeneration] Empty/missing '{input_field}' for item {item_id}"
                if fail_fast:
                    raise ValueError(msg)
                tqdm.write(f"⚠️ {msg} — skipping")
                return {"id": argument_id, "argument_id": argument_id, "records": [], "generated": 0, "cache_hits": 0, "failed": num_images, "processed": False, "prompt": None}

            prompt = str(prompt)
            records: list[dict] = []
            n_generated = n_cache_hits = n_failed = 0

            for rank in range(1, num_images + 1):
                image_id  = f"{argument_id}-{rank}{image_ext}"
                file_path = image_dir / image_id

                try:
                    cached = cache.get(model_name, image_size, prompt_nbr, argument_id, rank, image_ext) if cache else None
                    if cache and cached:
                        cache.copy_to(cached, file_path)
                        n_cache_hits += 1
                    else:
                        b64_str = model.generate(prompt)
                        if not b64_str:
                            raise ValueError("Model returned empty response")
                        save_base64_image(b64_str, file_path)
                        if cache:
                            cache.store(model_name, image_size, prompt_nbr, argument_id, rank, image_ext, file_path)
                    n_generated += 1

                    records.append({
                        "id":          argument_id,
                        "argument_id": argument_id,
                        "method":      method,
                        "prompt":      prompt,
                        "image_id":    image_id,
                        "rank":        rank,
                        "tag":         tag,
                    })

                except Exception as e:
                    tqdm.write(f"❌ Error generating {image_id}: {e}")
                    n_failed += 1

            return {
                "id":          argument_id,
                "argument_id": argument_id,
                "records":     records,
                "generated":   n_generated,
                "cache_hits":  n_cache_hits,
                "failed":      n_failed,
                "processed":   True,
                "prompt":      prompt,
                "item":        item,
            }

        # 6. Run — sequential or threaded
        metrics = {"arguments_processed": 0, "generated": 0, "cache_hits": 0, "failed": 0}
        # results keyed by original index to preserve order in results.jsonl
        results_by_index: dict[int, list[dict]] = {}
        prompt_sample: str | None = None

        pbar = tqdm(total=len(data), desc="Generating Images")
        pbar_lock = Lock()

        def run_and_track(i: int, item: dict):
            result = process_argument(i, item)
            with pbar_lock:
                pbar.update(1)
            return i, result

        try:
            if max_workers <= 1:
                for i, item in enumerate(data):
                    _, result = run_and_track(i, item)
                    # Merge immediately — no concurrency
                    if result["processed"]:
                        metrics["arguments_processed"] += 1
                        if prompt_sample is None:
                            prompt_sample = result["prompt"]
                    metrics["generated"]  += result["generated"]
                    metrics["cache_hits"] += result["cache_hits"]
                    metrics["failed"]     += result["failed"]
                    results_by_index[i]    = result["records"]
                    if result["records"]:
                        item["generated_images"] = result["records"]
            else:
                tqdm.write(f"🧵 ImageGeneration: multithreaded (workers={max_workers})")
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {
                        executor.submit(run_and_track, i, item): i
                        for i, item in enumerate(data)
                    }
                    metrics_lock = Lock()
                    for f in as_completed(futures):
                        i, result = f.result()
                        with metrics_lock:
                            if result["processed"]:
                                metrics["arguments_processed"] += 1
                                if prompt_sample is None:
                                    prompt_sample = result["prompt"]
                            metrics["generated"]  += result["generated"]
                            metrics["cache_hits"] += result["cache_hits"]
                            metrics["failed"]     += result["failed"]
                        results_by_index[i]    = result["records"]
                        if result["records"]:
                            result["item"]["generated_images"] = result["records"]
        finally:
            pbar.close()

        # 7. Write results.jsonl in original argument order
        with open(results_path, "w", encoding="utf-8") as f:
            for i in sorted(results_by_index):
                for record in results_by_index[i]:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            f"[ImageGeneration] Done: {metrics['generated']} images "
            f"({metrics['cache_hits']} from cache) "
            f"for {metrics['arguments_processed']} arguments"
        )
        print(f"[ImageGeneration] results.jsonl → {results_path}")

        # 8. Save one prompt example for inspection
        if prompt_sample is not None:
            (stage_dir / "prompt_sample.txt").write_text(prompt_sample, encoding="utf-8")

        return (
            metrics,
            {
                "images_dir":    str(image_dir),
                "results_jsonl": str(results_path),
                "image_count":   metrics["generated"],
            },
            data,
        )
