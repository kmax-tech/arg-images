import json
from typing import Tuple, Any

from src.stages.base import PipelineStage
from src.pipeline.registry import register_stage
from src.utils.stage_utils import get_item_id


def _build_aspect_lookup(artifacts: dict, source_task: str) -> dict[str, list[str]]:
    """Build {argument_id: [aspects]} from the generation stage's artifact."""
    predictions = artifacts.get(f"{source_task}.predictions", [])
    lookup: dict[str, list[str]] = {}
    for item in predictions:
        uid = item.get("id")
        pred = item.get("prediction")
        if uid is None or pred is None:
            continue
        aspects = pred.get("aspects", []) if isinstance(pred, dict) else []
        if aspects:
            lookup[str(uid)] = aspects
    return lookup


@register_stage("llm_aspect_ranking")
class LLMAspectRankingStage(PipelineStage):
    """
    Ranks generated aspects using an LLM.

    Reads aspects from the generation stage's artifact ('{source_task}.predictions'),
    calls the LLM (with ranking prompt/parser configured via stage-level llm override)
    to rank them by relevance to the claim, and outputs results as artifacts.

    Config override keys:
        source_task: str  — task name whose artifact contains aspect predictions
        claim_field: str  — field name for the claim text (default: "claim")
    """

    def run(
        self,
        model: Any,
        data: Any,
        cfg: Any,
        artifacts: dict,
        stage_cfg: Any,
    ) -> Tuple[dict, dict, Any]:

        co = (stage_cfg.config_override or {}) if stage_cfg else {}
        source_task = co.get("source_task", "")
        claim_field = co.get("claim_field", "claim")

        if not source_task:
            raise ValueError(
                "[LLMAspectRanking] 'source_task' must be set in config_override"
            )

        task_name = getattr(cfg.llm, "task_name", "aspect_ranking") if cfg.llm else "aspect_ranking"
        # Use stage-level llm_cfg task_name if available
        if stage_cfg and stage_cfg.llm_cfg:
            task_name = stage_cfg.llm_cfg.task_name or task_name

        print(f"[LLMAspectRanking] source_task={source_task}, task_name={task_name}")

        # Build lookup from generation artifact
        aspect_lookup = _build_aspect_lookup(artifacts, source_task)
        if not aspect_lookup:
            print("[LLMAspectRanking] No aspects found in artifacts — nothing to rank.")
            return {"total_items": 0, "ranked_items": 0, "skipped_items": 0}, {}, data

        records = data.to_records() if hasattr(data, "to_records") else data

        # Build LLM tasks
        tasks = []
        task_ids = []
        for i, item in enumerate(records):
            item_id = get_item_id(item, i)
            aspects = aspect_lookup.get(str(item_id), [])
            claim = item.get(claim_field, "")

            if not aspects or not claim:
                continue

            tasks.append({
                "claim": claim,
                "aspects": json.dumps(aspects),
                "item_id": str(item_id),
                "dataset_id": "pipeline",
            })
            task_ids.append(item_id)

        if not tasks:
            print("[LLMAspectRanking] No valid items to rank.")
            return {"total_items": len(records), "ranked_items": 0, "skipped_items": len(records)}, {}, data

        print(f"[LLMAspectRanking] Ranking aspects for {len(tasks)} items")

        # Run LLM
        results = model.run_llm_tasks(
            tasks=tasks,
            desc="LLM aspect ranking",
        )

        # Build output
        all_rankings = []
        ranked_count = 0
        for item_id, result in zip(task_ids, results):
            if result is not None:
                all_rankings.append({
                    "id": item_id,
                    "argument_id": item_id,
                    "prediction": result,
                })
                ranked_count += 1

        metrics = {
            "total_items": len(records),
            "ranked_items": ranked_count,
            "skipped_items": len(records) - ranked_count,
        }

        print(f"[LLMAspectRanking] Done: ranked {ranked_count}/{len(records)} items")

        stage_artifacts = {
            f"{task_name}.predictions": all_rankings,
        }

        return metrics, stage_artifacts, data
