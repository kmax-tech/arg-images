from src.pipeline.registry import register_stage
from src.stages.base import PipelineStage

@register_stage("normalize_text")
class NormalizeTextStage(PipelineStage):
    """
    Simple stage to lower-case and strip text.
    """
    def run(self, model, data, cfg, artifacts, stage_cfg=None):
        if hasattr(data, "to_records") and hasattr(data, "update_from_records"):
           records = data.to_records()
           for r in records:
               if "text" in r and isinstance(r["text"], str):
                   r["text"] = r["text"].strip().lower()
           
           data.update_from_records(records)
           return {}, {}, data
        else:
           # Fallback for list of dicts
           for r in data:
               if "text" in r and isinstance(r["text"], str):
                   r["text"] = r["text"].strip().lower()
           return {}, {}, data
