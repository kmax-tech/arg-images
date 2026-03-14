from collections import defaultdict, deque
from typing import Any, cast

from src.pipeline.registry import get_stage_fn
from src.pipeline.data_store import PipelineDataStore
from src.pipeline.runner import PipelineStageRunner
from src.models.model_registry import load_model
from src.models.models_base import LLMBaseModel
from src.config.config_classes import AppConfig


class PipelineExecutor:
    """
    Unified DAG executor for pipeline stages (Enrichment & Evaluation).
    """

    def __init__(self, cfg: AppConfig, exp, data: Any, artifacts=None):
        if exp is None:
            raise ValueError("PipelineExecutor requires exp=ExperimentManager")

        self.cfg = cfg
        self.exp = exp
        self.data = data

        # ------------------------------------------------------------
        # Stage configs
        # ------------------------------------------------------------
        if hasattr(cfg, "pipeline") and hasattr(cfg.pipeline, "stages"):
             self.stage_configs = cfg.pipeline.stages
        else:
            self.stage_configs = []
            
        if not self.stage_configs:
            print("⚠️ No stages defined in configuration.")

        # ------------------------------------------------------------
        # Global fallback model
        # ------------------------------------------------------------
        self.global_model_cfg = cfg.model
        self.global_llm_cfg = cfg.llm

        # ------------------------------------------------------------
        # Runtime artifacts
        # ------------------------------------------------------------
        self.artifacts = artifacts or {}

        # Load or initialize pipeline data
        self._load_or_init_pipeline_data()

        # ------------------------------------------------------------
        # DAG build & validation
        # ------------------------------------------------------------
        self.stage_map = {s.eval_name: s for s in self.stage_configs}
        self._validate_dependencies()
        self.topological_order = self._build_topological_order()

        # Stage executor
        self.runner = PipelineStageRunner(cfg, exp)

    # ==================================================================
    # Pipeline Data Store
    # ==================================================================
    def _load_or_init_pipeline_data(self):
        if not getattr(self.cfg.meta, "enable_pipeline_outputs", True):
            return

        pipeline_data_path = self.exp.exp_dir / "pipeline_outputs.json"

        if pipeline_data_path.exists():
            print("📂 Restoring pipeline data...")
            self.artifacts["pipeline_data"] = PipelineDataStore.from_disk(
                self.exp.exp_dir
            )
        else:
            self.artifacts["pipeline_data"] = PipelineDataStore()

    # ==================================================================
    # DAG validation
    # ==================================================================
    def _validate_dependencies(self):
        stage_names = set(self.stage_map.keys())

        for stage in self.stage_configs:
            for dep in stage.depends_on or []:
                if dep not in stage_names:
                    raise ValueError(
                        f"Stage '{stage.eval_name}' depends on unknown stage '{dep}'. "
                        f"Available stages: {list(stage_names)}"
                    )

    # ==================================================================
    # DAG build
    # ==================================================================
    def _build_topological_order(self):
        graph = defaultdict(list)
        indegree = defaultdict(int)

        for stage in self.stage_configs:
            name = stage.eval_name
            indegree.setdefault(name, 0)

            for dep in stage.depends_on or []:
                graph[dep].append(name)
                indegree[name] += 1

        queue = deque([s for s, deg in indegree.items() if deg == 0])
        order = []

        while queue:
            node = queue.popleft()
            order.append(node)
            for nxt in graph[node]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        if len(order) != len(self.stage_configs):
            raise ValueError("Cycle detected in pipeline DAG")

        print("📐 Execution order:", " → ".join(order))
        return order

    # ==================================================================
    # Per-stage model resolution (NO SIDE EFFECTS)
    # ==================================================================
    def get_model_for_stage(self, stage_cfg):
        if getattr(stage_cfg, "stage_type", None) == "calculator":
            return None

        stage_model_cfg = getattr(stage_cfg, "model_cfg", None)
        stage_llm_cfg = getattr(stage_cfg, "llm_cfg", None)

        if stage_model_cfg and stage_llm_cfg:
            print(f"🔄 Using FULL override MODEL+LLM for stage '{stage_cfg.eval_name}'")
            return load_model(stage_model_cfg, stage_llm_cfg, self.cfg.meta)

        if stage_model_cfg:
            print(f"🔧 Using override MODEL + GLOBAL LLM for stage '{stage_cfg.eval_name}'")
            return load_model(stage_model_cfg, self.global_llm_cfg, self.cfg.meta)

        if stage_llm_cfg:
            print(f"🧩 Using GLOBAL MODEL + override LLM for stage '{stage_cfg.eval_name}'")
            return load_model(self.global_model_cfg, stage_llm_cfg, self.cfg.meta)
            
        # Fallback: check if global model config is valid. If not, return None. 
        # (Some stages might not need a model at all)
        if not self.global_model_cfg or not self.global_model_cfg.model_type:
             return None

        print(f"↩️ Using global fallback model for stage '{stage_cfg.eval_name}'")
        return load_model(self.global_model_cfg, self.global_llm_cfg, self.cfg.meta)

    def resolve_stage_configs(self, stage_cfg):
        """
        Resolve the effective model_cfg and llm_cfg used for this stage.
        Returns (model_cfg, llm_cfg).
        """
        if getattr(stage_cfg, "stage_type", None) == "calculator":
            return None, None

        model_cfg = stage_cfg.model_cfg or self.global_model_cfg
        llm_cfg = stage_cfg.llm_cfg or self.global_llm_cfg

        return model_cfg, llm_cfg

    # ==================================================================
    # RUN PIPELINE
    # ==================================================================
    def run(self):
        """Runs pipeline in topological order."""
        all_metrics = {}

        # --------------------------------------------------
        # One-shot: save static reproducibility artifacts
        # --------------------------------------------------
        self.exp.save_config_snapshot()

        for stage_name in self.topological_order:
            stage_cfg = self.stage_map[stage_name]

            # --------------------------------------------------
            # Resolve function from stage_type
            # --------------------------------------------------
            stage_type = getattr(stage_cfg, "stage_type", None)
            if not stage_type:
                raise ValueError(
                    f"Stage '{stage_cfg.eval_name}' is missing 'stage_type'."
                )

            try:
                stage_fn = get_stage_fn(stage_type)
            except ValueError as e:
                raise ValueError(
                    f"Could not resolve stage type: '{stage_type}' for stage '{stage_cfg.eval_name}'. "
                    f"Ensure it is registered via @register_stage."
                ) from e

            # --------------------------------------------------
            # Resolve model (or None)
            # --------------------------------------------------
            model = self.get_model_for_stage(stage_cfg)
            model_cfg, llm_cfg = self.resolve_stage_configs(stage_cfg)

            # --------------------------------------------------
            # Record per-stage execution (in memory)
            # --------------------------------------------------
            self.exp.record_stage_execution(
                stage_name=stage_cfg.eval_name,
                stage_cfg=stage_cfg,
                model_cfg=model_cfg,
                llm_cfg=llm_cfg,
            )

            # --------------------------------------------------
            # Reset LLM stats
            # --------------------------------------------------
            if isinstance(model, LLMBaseModel):
                model.llm_stats.reset()

            # --------------------------------------------------
            # Execute stage
            # --------------------------------------------------
            new_metrics, new_artifacts, updated_data = self.runner.execute_stage(
                stage_name=stage_name,
                stage_cfg=stage_cfg,
                stage_fn=stage_fn,
                current_artifacts=self.artifacts,
                model=model,
                llm_cfg=llm_cfg,
                data=self.data,
            )

            # --------------------------------------------------
            # Update data if stage returned it
            # --------------------------------------------------
            if updated_data is not None:
                print(f"📦 Stage '{stage_name}' updated the dataset.")
                self.data = updated_data

            # --------------------------------------------------
            # LLM diagnostics
            # --------------------------------------------------
            if model and hasattr(model, "llm_stats") and cast(Any, model).llm_stats:
                stats = cast(Any, model).llm_stats
                self.exp.save_llm_stage_stats(stage_name, stats)

                if (
                    isinstance(model, LLMBaseModel)
                    and getattr(model.llm_stats, "parse_diagnostics", None)
                ):
                    parser_id = getattr(
                        model.parser, "cache_id", model.parser.__class__.__name__
                    )
                    self.exp.save_parse_diagnostics(
                        stage_name,
                        model.llm_stats.parse_diagnostics.get(parser_id, []),
                    )

                if stats.retry_exhausted_items:
                    print(
                        f"⚠️ Stage '{stage_name}' completed with "
                        f"{len(stats.retry_exhausted_items)} failed items after retries"
                    )

            # --------------------------------------------------
            # Merge artifacts
            # --------------------------------------------------
            self.artifacts.update(new_artifacts)

            # Persist pipeline data
            if "pipeline_data" in self.artifacts:
                self.exp.save_pipeline_data(self.artifacts["pipeline_data"])

            all_metrics[stage_name] = new_metrics

        # --------------------------------------------------
        # PIPELINE FINISHED SUCCESSFULLY
        # --------------------------------------------------
        self.exp.write_pipeline_status(stage_names=self.topological_order)
        return all_metrics

