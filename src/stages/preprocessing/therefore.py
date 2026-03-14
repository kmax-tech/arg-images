import re
from typing import Tuple, Any

from src.pipeline.registry import register_stage
from src.stages.base import PipelineStage

@register_stage("therefore")
class ThereforeStage(PipelineStage):
    """
    Heuristic derivation using the 'therefore' pattern.
    Previously implemented as a functional operator suitable for DeriveStage.
    Now a standalone pipeline stage.
    """
    
    def run(self, model, data, cfg, artifacts, stage_cfg=None) -> Tuple[dict, dict, Any]:
        print("\n--- Stage: Therefore Heuristic ---")
        
        # 1. Get Data
        if hasattr(data, "to_records"):
             records = data.to_records()
        else:
             records = data # Assume list
             
        # 2. Process
        output_records = list(self.therefore_heuristic(records))
        
        # 3. Update Dataset
        if hasattr(data, "update_from_records"):
             data.update_from_records(output_records)
             
        metrics = {
             "count": len(output_records),
             "needs_annotation": sum(1 for r in output_records if r.get("needs_annotation", False))
        }
        
        return metrics, {}, data


    def therefore_heuristic(self, records, derived_version="therefore_v1"):
        """
        Original logic from src/data_enrichment/operators/therefore.py
        """
        split_token = "therefore"

        for record in records:
            text = record.get("text", "")
            text_lower = text.lower()

            output = dict(record)
            output.setdefault("derived", {})

            # ----------------------------------------
            # Heuristic applicability check
            # ----------------------------------------
            if split_token not in text_lower:
                output["needs_annotation"] = True
                
                output["derived"]["therefore"] = {
                    "method": "therefore_heuristic",
                    "status": "failed",
                    "reason": "no_therefore",
                    "version": derived_version,
                }
                yield output
                continue

            # ----------------------------------------
            # Split text
            # ----------------------------------------
            idx = text_lower.index(split_token)
            before = text[:idx]
            after = text[idx + len(split_token):]

            premises = re.findall(r"\[(.*?)\]", before)
            claims = re.findall(r"\[(.*?)\]", after)

            # ----------------------------------------
            # Heuristic success condition
            # ----------------------------------------
            if len(claims) != 1:
                output["needs_annotation"] = True
                
                output["derived"]["therefore"] = {
                    "method": "therefore_heuristic",
                    "status": "failed",
                    "reason": "multiple_or_no_claims",
                    "version": derived_version,
                }
                yield output
                continue

            # ----------------------------------------
            # Heuristic success
            # ----------------------------------------
            output["derived"]["therefore"] = {
                "method": "heuristic",
                "task": "premise_claim_detection",
                "parser": "therefore_heuristic",
                "status": "success",
                "version": derived_version,
                "result": {
                    "claim": claims[0],
                    "premises": premises,
                },
            }

            output["needs_annotation"] = False
            yield output
