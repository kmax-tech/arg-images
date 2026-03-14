# experiments/utils/run_checker.py

# """
# Lightweight run checker (Option A).

# A run is considered equivalent iff:
# - pipeline_status.json exists and status == "success"
# - The following fields match:
#     - meta.experiment_name
#     - model.model_name
#     - llm.task_name
#     - eval_pipeline.eval_name
#     - meta.prompt_nbr

# Directory traversal semantics are delegated to config_walker.
# """

# from pathlib import Path
# from typing import List

# from src.config.config_classes import AppConfig
# from experiments.utils.config_walker import scan_dirs_for_configs


# # ---------------------------------------------------------------------
# # Core matcher
# # ---------------------------------------------------------------------


# def _matches_key_fields(cfg: AppConfig, run_cfg: dict) -> bool:
#     """
#     Compare only the authoritative equivalence fields.
#     """
#     return (
#         run_cfg.get("meta", {}).get("experiment_name") == cfg.meta.experiment_name
#         and run_cfg.get("meta", {}).get("prompt_nbr") == cfg.meta.prompt_nbr
#         and run_cfg.get("data", {}).get("data_name") == cfg.data.data_name
#         and run_cfg.get("model", {}).get("model_name") == cfg.model.model_name
#         and run_cfg.get("llm", {}).get("task_name") == (cfg.llm.task_name if cfg.llm else None)
#         and run_cfg.get("eval_pipeline", {}).get("eval_name") == cfg.eval_pipeline.eval_name
#     )


# # ---------------------------------------------------------------------
# # Public API
# # ---------------------------------------------------------------------
# def has_completed_equivalent_run(
#     cfg: AppConfig,
#     *,
#     run_dirs: List[Path],
# ) -> bool:
#     """
#     Returns True iff a successful run exists with matching:
#     - meta.experiment_name
#     - meta.prompt_nbr
#     - data.data_name
#     - model.model_name
#     - llm.task_name
#     - eval_pipeline.eval_name
#     """
#     runs = scan_dirs_for_configs(
#         dirs=[str(d) for d in run_dirs],
#         fail_fast=False,
#     )

#     for run in runs:
#         run_cfg = run["config"]

#         if _matches_key_fields(cfg, run_cfg):
#             return True

#     return False
