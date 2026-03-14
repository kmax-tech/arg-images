import importlib
from typing import Tuple, Any
from src.pipeline.registry import register_stage
from src.stages.base import PipelineStage

@register_stage("derive_stage")
class DeriveStage(PipelineStage):
    """
    Adapter for legacy 'derive' operators.
    """
    def run(self, model, data, cfg, artifacts, stage_cfg=None) -> Tuple[dict, dict, Any]:
        
        # 1. Config
        if not stage_cfg or not stage_cfg.config_override:
             raise ValueError("derive_stage requires 'config_override' with 'operator' defined.")
             
        operator_path = stage_cfg.config_override.get("operator")
        if not operator_path:
            raise ValueError("derive_stage config_override must specify 'operator'.")

        params = stage_cfg.config_override.get("params", {})
        
        # 2. Resolve Operator
        # Logic: A) Full path, B) Short name -> src.data_enrichment.operators.<name>
        
        if "." in operator_path:
            module_name, func_name = operator_path.rsplit(".", 1)
        else:
            module_name = f"src.data_enrichment.operators.{operator_path}"
            func_name = f"{operator_path}_heuristic" 

        try:
            module = importlib.import_module(module_name)
            if hasattr(module, func_name):
                operator_fn = getattr(module, func_name)
            elif hasattr(module, operator_path):
                 operator_fn = getattr(module, operator_path)
            else:
                 raise ImportError(f"Found module '{module_name}' but could not find function '{func_name}' or '{operator_path}'.")
        except ImportError:
            raise ImportError(f"Could not load operator '{operator_path}'. Tried module '{module_name}'.")

        print(f"🚀 Running Derive Operator: {func_name} ...")

        # 3. Prepare Data
        if hasattr(data, "to_records"):
            records = data.to_records()
        else:
            records = data # assume list of dicts

        # 4. Execute
        result_iter = operator_fn(records, **params)
        new_records = list(result_iter)
        
        # 5. Update
        if hasattr(data, "update_from_records"):
            data.update_from_records(new_records)
            return {}, {}, data
        else:
            return {}, {}, new_records
