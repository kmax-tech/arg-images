from pathlib import Path
from typing import Tuple, Any, List

from tqdm import tqdm
from src.stages.base import PipelineStage
from src.pipeline.registry import register_stage
from src.utils.image_utils import resolve_image_path, load_image_as_base64
from src.utils.argument_image_data import load_canonical_argument_map, resolve_canonical_row


@register_stage("aspect_detection")
class AspectDetectionStage(PipelineStage):
    """
    Uses a vision-capable LLM to evaluate whether each aspect is
    visually present in each generated image.

    For each item, iterates over all (image, aspect) pairs and prompts
    the model to rate presence on a 1-3 scale.

    Outputs:
        <stage_dir>/aspect_detection_results.json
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
        aspects_field = co.get("aspects_field", "canonical_aspects")
        base_image_dir = Path(co.get("base_image_dir", "data/runs-submitted"))
        max_tokens = int(co.get("max_tokens", 300))
        team_filter = co.get("team", None)
        allowed_teams = None
        if team_filter is None:
            allowed_teams = None
        elif isinstance(team_filter, str):
            allowed_teams = {team_filter}
        elif isinstance(team_filter, (list, tuple, set)):
            allowed_teams = {str(t) for t in team_filter}
        else:
            raise ValueError(
                "Invalid team filter. Use None, a string team, or a list of teams."
            )
        canonical_arguments_path = co.get(
            "canonical_arguments_path", "data/canonical/arguments_canonical.jsonl"
        )

        backend_name = getattr(getattr(model, "backend", None), "name", "none")
        model_name = getattr(getattr(model, "model_cfg", None), "model_name", "unknown")
        print(f"[AspectDetection] model={model_name} backend={backend_name}, aspects_field={aspects_field}")
        print(f"[AspectDetection] base_image_dir={base_image_dir}")
        if allowed_teams is None:
            print("[AspectDetection] team filter=None (processing all teams)")
        else:
            print(f"[AspectDetection] team filter={sorted(allowed_teams)}")
        print(f"[AspectDetection] canonical_arguments_path={canonical_arguments_path}")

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
            "total_pairs": 0,
            "successful": 0,
            "failed": 0,
            "avg_score": 0.0,
        }
        score_sum = 0.0
        prompt_debug_payload = None

        for i, item in enumerate(tqdm(data, desc="Aspect detection")):
            if allowed_teams is not None and item.get("team") not in allowed_teams:
                continue

            normalized = resolve_canonical_row(
                item=item,
                idx=i,
                canonical_map=canonical_map,
                aspects_field=aspects_field,
            )
            argument_id = normalized["argument_id"]
            argument_text = normalized["claim"]
            aspects = normalized["canonical_aspects"]
            image_keys = [normalized["image_id"]]

            if not aspects or not image_keys:
                continue

            item_results = []

            for img_key in image_keys:
                img_path, err = resolve_image_path(base_image_dir, img_key)
                if err or img_path is None:
                    print(f"[AspectDetection] {err}")
                    metrics["failed"] += len(aspects)
                    metrics["total_pairs"] += len(aspects)
                    continue

                # Load and encode image once per image
                img_b64, mime = load_image_as_base64(img_path)

                for aspect in aspects:
                    metrics["total_pairs"] += 1

                    if prompt_debug_payload is None:
                        prompt_debug_payload = {
                            "template_name": getattr(getattr(model, "template", None), "name", "unknown"),
                            "fields": {"aspect": aspect, "argument": argument_text},
                        }

                    parsed = model.run_llm_call(
                        aspect=aspect,
                        argument=argument_text,
                        image_b64=img_b64,
                        mime_type=mime,
                        max_tokens=max_tokens,
                        item_id=f"{argument_id}/{img_key}/{aspect}",
                        dataset_id=dataset_id,
                    )

                    # run_llm_call returns {"prediction": None, "error": ..} on final failure
                    if isinstance(parsed, dict) and parsed.get("error"):
                        print(
                            f"[AspectDetection] Failed for {argument_id}/{img_key}/{aspect}: "
                            f"{parsed.get('error', 'unknown')}"
                        )
                        metrics["failed"] += 1
                        continue

                    try:
                        score = parsed.get("score")
                        if score not in (1, 2, 3):
                            raise ValueError(f"Invalid score: {score}")

                        result = {
                            "argument_id": argument_id,
                            "image_key": img_key,
                            "image_id": item.get("image_id", img_key),
                            "team": item.get("team"),
                            "run_id": item.get("run_id"),
                            "aspect": aspect,
                            "score": score,
                            "reasoning": parsed.get("reasoning", ""),
                        }
                        item_results.append(result)
                        metrics["successful"] += 1
                        score_sum += score

                    except Exception as e:
                        print(
                            f"[AspectDetection] Failed for {argument_id}/{img_key}/{aspect}: {e}"
                        )
                        metrics["failed"] += 1

            all_results.extend(item_results)

            # Attach results to item
            item["aspect_detection"] = item_results

        # -----------------------
        # 5. Compute metrics
        # -----------------------
        if metrics["successful"] > 0:
            metrics["avg_score"] = round(score_sum / metrics["successful"], 3)

        print(f"[AspectDetection] Done: {metrics['successful']}/{metrics['total_pairs']} pairs, avg_score={metrics['avg_score']}")

        pipeline_data = artifacts.get("pipeline_data")
        if pipeline_data is not None:
            pipeline_data.add_output(
                stage_name="aspect_detection",
                field="results",
                values=[item.get("aspect_detection", []) for item in data],
            )

        artifacts_out = {
            "aspect_detection_results": all_results,
            "aspect_detection_count": len(all_results),
        }
        if prompt_debug_payload is not None:
            artifacts_out["__prompt_debug"] = prompt_debug_payload

        return metrics, artifacts_out, data
