from pathlib import Path
from typing import Tuple, Any, List

from tqdm import tqdm
from src.stages.base import PipelineStage
from src.pipeline.registry import register_stage
from src.utils.image_utils import resolve_image_path, load_image_as_base64
from src.utils.argument_image_data import load_canonical_argument_map, resolve_canonical_row


@register_stage("image_description")
class ImageDescriptionStage(PipelineStage):
    """
    Uses a vision-capable LLM to describe what is visually depicted
    in each generated image, given the argumentative claim as context.

    For each item, iterates over all images and produces a textual
    description of the visual content.

    Outputs:
        <stage_dir>/image_description_results.json
    """

    def run(
        self,
        model: Any,
        data: List[dict],
        cfg: Any,
        artifacts: dict,
        stage_cfg: Any,
    ) -> Tuple[dict, dict, Any]:
        if not data:
            return {}, {}, []

        # -----------------------
        # 2. Config from stage_cfg.config_override
        # -----------------------
        co = (stage_cfg.config_override or {}) if stage_cfg else {}
        dataset_id = co.get("dataset_id", "default_dataset")
        base_image_dir = Path(co.get("base_image_dir", "data/runs-submitted"))
        max_tokens = int(co.get("max_tokens", 300))
        aspects_field = co.get("aspects_field", "canonical_aspects")
        team_filter = co.get("team")
        canonical_arguments_path = co.get(
            "canonical_arguments_path", "data/canonical/arguments_canonical.jsonl"
        )
        model_name = getattr(getattr(model, "model_cfg", None), "model_name", "unknown")
        backend_name = getattr(getattr(model, "backend", None), "name", "none")

        print(f"[ImageDescription] model={model_name} backend={backend_name}")
        print(f"[ImageDescription] base_image_dir={base_image_dir}")
        if team_filter:
            print(f"[ImageDescription] team filter={team_filter}")
        print(f"[ImageDescription] canonical_arguments_path={canonical_arguments_path}")

        canonical_map = load_canonical_argument_map(canonical_arguments_path)
        if not canonical_map:
            raise ValueError(
                "canonical_arguments_path is required and must contain argument records."
            )

        # -----------------------
        # 3. Process items
        # -----------------------
        all_results = []
        metrics = {
            "total_images": 0,
            "successful": 0,
            "failed": 0,
        }
        prompt_debug_payload = None

        for i, item in enumerate(tqdm(data, desc="Image description")):
            if team_filter and item.get("team") != team_filter:
                continue

            normalized = resolve_canonical_row(
                item=item,
                idx=i,
                canonical_map=canonical_map,
                aspects_field=aspects_field,
            )
            argument_id = normalized["argument_id"]
            claim = normalized["claim"]
            image_id = normalized["image_id"]
            aspects = normalized["canonical_aspects"]
            metrics["total_images"] += 1

            img_path, err = resolve_image_path(base_image_dir, image_id)
            if err or img_path is None:
                print(f"[ImageDescription] {err}")
                metrics["failed"] += 1
                continue

            # Load and encode image
            img_b64, mime = load_image_as_base64(img_path)

            if prompt_debug_payload is None:
                prompt_debug_payload = {
                    "fields": {"claim": claim},
                }

            try:
                parsed = model.run_llm_call(
                    claim=claim,
                    image_b64=img_b64,
                    mime_type=mime,
                    max_tokens=max_tokens,
                    item_id=f"{argument_id}/{image_id}",
                    dataset_id=dataset_id,
                )

                # run_llm_call returns {"prediction": None, "error": ..} on final failure
                if isinstance(parsed, dict) and parsed.get("error"):
                    raise ValueError(parsed["error"])

                description = parsed.get("description")
                if not description or not isinstance(description, str):
                    raise ValueError(f"Invalid description: {description}")

                result = {
                    "argument_id": argument_id,
                    "image_key": image_id,
                    "image_id": image_id,
                    "team": item.get("team"),
                    "run_id": item.get("run_id"),
                    "description": description,
                }
                all_results.append(result)
                metrics["successful"] += 1
                item["image_descriptions"] = [result]
                item["claim"] = claim
                item[aspects_field] = aspects

            except Exception as e:
                print(
                    f"[ImageDescription] Failed for {argument_id}/{image_id}: {e}"
                )
                metrics["failed"] += 1

        print(
            f"[ImageDescription] Done: {metrics['successful']}/{metrics['total_images']} images"
        )

        artifacts_out = {
            "image_description_results": all_results,
            "image_description_count": len(all_results),
        }
        if prompt_debug_payload is not None:
            artifacts_out["__prompt_debug"] = prompt_debug_payload

        return metrics, artifacts_out, data
