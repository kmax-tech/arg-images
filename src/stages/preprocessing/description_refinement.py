from typing import Tuple, Any, List

from tqdm import tqdm
from src.stages.base import PipelineStage
from src.pipeline.registry import register_stage
from src.prompts.prompt_registry import PROMPT_REGISTRY
from src.prompts.prompts_base import PromptRenderer
from src.utils.llm_response_utils import parse_model_json_response
from src.utils.stage_utils import get_item_id


@register_stage("description_refinement")
class DescriptionRefinementStage(PipelineStage):
    """
    Refines verbose image descriptions using a text-only LLM call.

    For each description produced by ImageDescriptionStage, asks an LLM to
    extract the most visually salient elements that are relevant to the
    canonical aspects.  The resulting shorter, focused text is then used for
    SBERT similarity in a second pass.

    Reads from:   item[description_field]   (default: "image_descriptions")
    Writes to:    item[output_field]         (default: "image_descriptions_refined")

    Both fields share the same list-of-dicts structure:
      [{argument_id, image_key, image_id, team, run_id, description}, ...]

    Requires a model backend that implements generate(prompt, max_tokens).
    A standard text LLM (e.g. openai_gpt41_nano) is sufficient — no image
    input is needed for this stage.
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

        co = (stage_cfg.config_override or {}) if stage_cfg else {}
        description_field = co.get("description_field", "image_descriptions")
        output_field      = co.get("output_field",      "image_descriptions_refined")
        aspects_field     = co.get("aspects_field",     "canonical_aspects")
        max_tokens        = int(co.get("max_tokens", 200))

        backend = getattr(model, "backend", None)
        if backend is None:
            raise ValueError(
                "DescriptionRefinementStage requires a configured model backend."
            )
        if not hasattr(backend, "generate"):
            raise ValueError(
                f"Backend '{type(backend).__name__}' does not implement generate(). "
                "Use a text-capable LLM (e.g. openai_gpt41_nano)."
            )

        model_name = getattr(getattr(model, "model_cfg", None), "model_name", "unknown")
        print(f"[DescriptionRefinement] model={model_name}")
        print(f"[DescriptionRefinement] description_field={description_field} → {output_field}")

        prompt_template = PROMPT_REGISTRY.get("description_refinement")

        all_results = []
        metrics = {
            "total_descriptions": 0,
            "successful": 0,
            "failed": 0,
            "skipped_no_descriptions": 0,
        }

        for i, item in enumerate(tqdm(data, desc="Description refinement")):
            item_id      = get_item_id(item, i)
            descriptions = item.get(description_field, [])
            aspects      = item.get(aspects_field, [])

            if not descriptions:
                metrics["skipped_no_descriptions"] += 1
                continue

            aspects_str = ", ".join(str(a) for a in aspects) if aspects else "visual content"

            refined_entries = []
            for desc_entry in descriptions:
                if not isinstance(desc_entry, dict):
                    continue

                description = desc_entry.get("description", "")
                if not description:
                    metrics["failed"] += 1
                    metrics["total_descriptions"] += 1
                    continue

                metrics["total_descriptions"] += 1
                try:
                    prompt_text = PromptRenderer.render(
                        prompt_template,
                        {"description": description, "aspects": aspects_str},
                    )
                    raw = backend.generate(prompt=prompt_text, max_tokens=max_tokens)
                    parsed = parse_model_json_response(raw)

                    refined = parsed.get("refined_description")
                    if not refined or not isinstance(refined, str):
                        raise ValueError(f"Invalid refined_description: {refined!r}")

                    entry = {
                        "id":          item_id,
                        "argument_id": item_id,
                        "image_key":   desc_entry.get("image_key", ""),
                        "image_id":    desc_entry.get("image_id",  desc_entry.get("image_key", "")),
                        "team":        desc_entry.get("team"),
                        "run_id":      desc_entry.get("run_id"),
                        "description": refined,
                        "original_description": description,
                    }
                    refined_entries.append(entry)
                    all_results.append(entry)
                    metrics["successful"] += 1

                except Exception as e:
                    print(
                        f"[DescriptionRefinement] Failed for "
                        f"{item_id}/{desc_entry.get('image_key', '?')}: {e}"
                    )
                    metrics["failed"] += 1

            item[output_field] = refined_entries

        print(
            f"[DescriptionRefinement] Done: "
            f"{metrics['successful']}/{metrics['total_descriptions']} descriptions refined"
        )

        artifacts_out = {
            "description_refinement_results": all_results,
            "description_refinement_count":   len(all_results),
        }

        return metrics, artifacts_out, data
