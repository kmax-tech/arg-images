from typing import List
from src.pipeline.registry import register_stage # Use register_stage, NOT register_evaluator (unifying)
from src.stages.llm import LLMStage

@register_stage("fallacies_binary")
class FallacyBinaryStage(LLMStage):
    """
    Evaluates text for fallacies using LLM.
    Writes formatted predictions for downstream use.
    """
    
    def save_to_dataset(self, data, results: List[dict], task_name: str):
        # Override: Do NOT write to 'derived'. 
        # Evaluation stages typically just produce artifacts/metrics.
        # But if we really want to save them for 'bayes_compute'...
        
        # The original code did:
        # pipeline_data.add_output(stage_name="fallacies_binary", field="predictions", values=binary_results)
        # artifacts["fallacies_binary.predictions"] = binary_results
        
        # It did NOT write to the global 'data' object (record enrichment).
        # So we pass here.
        pass

    def format_results(self, raw_results: List[dict], task_name: str) -> List[dict]:
        # raw_results are from run_llm_batched: [{id:..., prediction:..., ...}]
        # We want: [{id:..., type: prediction}]
        
        formatted = []
        for item in raw_results:
            sample_id = item.get("id")
            val = item.get("prediction")
            formatted.append({"id": sample_id, "type": val})
            
        return formatted

    def run(self, model, data, cfg, artifacts, stage_cfg=None):
        # We need to make sure 'pipeline_data' is updated if it exists (legacy compat)
        metrics, stage_artifacts, _ = super().run(model, data, cfg, artifacts, stage_cfg)
        
        # Legacy pipeline_data support
        results = stage_artifacts.get(f"{get_task_name(stage_cfg, cfg)}.predictions")
        if results and "pipeline_data" in artifacts:
             artifacts["pipeline_data"].add_output(
                stage_name="fallacies_binary",
                field="predictions",
                values=results
            )
            
        return metrics, stage_artifacts, data

def get_task_name(stage_cfg, cfg):
    return getattr(stage_cfg, "task_name", getattr(cfg.llm, "task_name", "unknown_task"))
