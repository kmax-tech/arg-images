from typing import Tuple, Any, List

from src.pipeline.registry import register_stage
from src.stages.base import PipelineStage
from src.utils.llm_batching import run_llm_batched
from src.experiment.provenance_utils import llm_provenance


@register_stage("llm_enrichment")
class LLMStage(PipelineStage):
    """
    Base class for LLM-based stages (Enrichment & Evaluation).
    Encapsulates:
      - Data Preparation
      - Batch Execution (run_llm_batched)
      - Output Formatting & Storage
    """

    def run(
        self, 
        model: Any, 
        data: Any, 
        cfg: Any, 
        artifacts: dict, 
        stage_cfg: Any
    ) -> Tuple[dict, dict, Any]:
        
        # 1. Config
        # Support recursive fallback: stage_cfg -> cfg.llm
        # But run_llm_batched usually takes model/dataset.
        task_name = getattr(stage_cfg, "task_name", getattr(cfg.llm, "task_name", "unknown_task"))
        batch_size = getattr(stage_cfg, "batch_size", getattr(cfg.llm, "batch_size", 50))
        input_field = getattr(stage_cfg, "input_field", "text")
        
        # Output field logic: 
        # By default write to Derived.<task_name> UNLESS specific logic overrides it.
        # But wait, run_llm_batched WRITES to the dataset.
        # If we want custom formatting, we might need to intercept the results.
        # run_llm_batched returns the list of predictions.
        
        print(f"🚀 Running LLM Stage: {task_name}")

        # 2. Debug Prompt payload (Optional, stage-driven)
        prompt_debug_payload = None
        if hasattr(data, "to_records"):
            recs = data.to_records()
            if recs:
                try:
                    fields = model.parser.extract_fields_from_record(recs[0])
                    fields = model.parser.prepare_fields(fields)
                    prompt_debug_payload = {
                        "template_name": cfg.llm.template,
                        "fields": fields,
                    }
                except Exception as e:
                    print(f"[LLMStage][WARN] Could not prepare prompt debug payload: {e}")

        # 3. Execution
        # We assume run_llm_batched handles the heavy lifting.
        # Crucially: output_field=None prevents auto-writing IF we want to format manually.
        # But ArgumentDataset.update_from_records is efficient.
        # Let's let run_llm_batched write raw results if we want standard behavior.
        # But for custom formatting (fallacies_binary), we want to process the list.
        
        results = run_llm_batched(
            model=model,
            dataset=data,
            batch_size=batch_size,
            input_field=input_field,
            output_field=None, # We handle writing to allow formatting
            dataset_id="pipeline",
            desc=f"Processing {task_name}"
        )
        
        # 4. Process & Format Results
        formatted_results = self.format_results(results, task_name)
        
        # 5. Save Back to Dataset
        # If the stage is intended to enrich data.
        self.save_to_dataset(data, formatted_results, task_name)
        
        # 6. Artifacts & Metrics
        metrics = self.calculate_metrics(formatted_results)
        
        stage_artifacts = {
            "provenance": {
                "task_name": task_name,
                "llm": llm_provenance(model, cfg.llm, cfg.meta),
            },
            # Allow subclasses to add more (e.g. detailed predictions list)
            f"{task_name}.predictions": formatted_results
        }
        if prompt_debug_payload is not None:
            stage_artifacts["__prompt_debug"] = prompt_debug_payload
        
        # Pipeline Data Store (legacy/inter-stage comms)
        # Some stages need to push data to 'pipeline_data' artifact for valid/train splits etc.
        # We can handle that here if needed.
        
        return metrics, stage_artifacts, data

    def format_results(self, raw_results: List[dict], task_name: str) -> List[dict]:
        """
        Override this to change how LLM outputs are structured.
        Default: Return as-is (standard enrichment format).
        """
        # Default behavior: Match the old 'derived' structure? 
        # Or just return the raw prediction dicts?
        # run_llm_batched returns items with 'prediction' key.
        return raw_results

    def save_to_dataset(self, data: Any, results: List[dict], task_name: str):
        """
        Writes results back to the dataset.
        Default: Updates 'derived.<task_name>' with the result.
        """
        # If we have a dataset object with update capability
        if hasattr(data, "update_from_records") and results:
             update_records = []
             for item in results:
                 rec_id = item.get("id")
                 if rec_id is None:
                     continue
                 val = item.get("prediction")
                 update_records.append({
                     "id": rec_id,
                     "derived": {task_name: val}
                 })
             data.update_from_records(update_records)

    def calculate_metrics(self, results: List[dict]) -> dict:
        """
        Compute summary metrics.
        """
        return {"count": len(results)}
