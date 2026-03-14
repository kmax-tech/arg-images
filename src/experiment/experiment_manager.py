# src/experiment/experiment_manager.py
from __future__ import annotations
import warnings
import json
from src.experiment.checkpoint_manager import CheckpointManager
from src.experiment.metrics_logger import MetricsLogger
from src.experiment.artifact_manager import ArtifactManager
from src.experiment.reproducibility_manager import ReproducibilityManager
from src.experiment.run_tracker import RunTracker
from src.experiment.run_context import RunContext
from src.config.config_classes import AppConfig
from src.pipeline.data_store import PipelineDataStore
from src.utils.serialization import save_json, normalize_config
from datetime import datetime
from dataclasses import asdict

class ExperimentManager:
    """
    Orchestrates experiment directory, checkpoints, metrics,
    artifacts, reproducibility bundle, and final model saving.

    Reproducibility lifecycle:
      1. save_config_snapshot()       — once at pipeline start
      2. record_stage_execution()     — per stage (in-memory)
      3. finish()                     — flushes model_usage.json, manifest, trackers
    """

    def __init__(self, cfg: AppConfig, ctx: RunContext):
        self.cfg = cfg
        self.ctx = ctx
        self.exp_dir = ctx.exp_dir
        self.run_type = ctx.run_type

        self.exp_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoints = CheckpointManager(self.exp_dir / "checkpoints")
        self.metrics = MetricsLogger(self.exp_dir / "metrics")
        self.artifacts = ArtifactManager(self.exp_dir / "artifacts")
        self.repro = ReproducibilityManager(self.exp_dir)

        # In-memory accumulator for per-stage model/config usage
        self._model_usage = {
            "experiment_name": cfg.meta.experiment_name,
            "run_id": cfg.meta.run_id,
            "combo_name": ctx.exp_dir.parent.name,
            "stages": {},
        }

        self.tracker = self._init_tracker()

    # -------------------------------------------------
    def _init_tracker(self):
        """Start MLflow/W&B runs if enabled in config."""
        params = {}
        param_error = None

        try:
            params = self.cfg.to_dict()
        except Exception as e:
            param_error = repr(e)
            warnings.warn(
                f"[ExperimentManager] Failed to serialize config for tracking. "
                f"Continuing without params. Error: {e}"
            )

        run_name = getattr(self.cfg.meta, "run_name", None) or self.exp_dir.name
        tags = {
            "experiment": getattr(self.cfg.meta, "experiment_name", ""),
            "combo": self.ctx.exp_dir.parent.name,
            "task": getattr(self.cfg, "task_name", None) or self.run_type,
            "run_type": self.run_type,
        }

        tracker = RunTracker(
            cfg=self.cfg.tracking,
            run_name=run_name,
            run_type=self.run_type,
            exp_dir=self.exp_dir,
            params=params,
            tags=tags,
            param_error=param_error,
        )
        return tracker

    # =================================================
    # Reproducibility
    # =================================================

    def save_config_snapshot(self):
        """Save static reproducibility artifacts. Call once before the stage loop."""
        self.repro.save_config_snapshot(self.cfg)

        if self.tracker:
            for file in ["config_used.yaml", "environment.json"]:
                path = self.exp_dir / file
                if path.exists():
                    self.tracker.log_artifact(path, artifact_path="repro")

    def record_stage_execution(
        self,
        stage_name: str,
        stage_cfg=None,
        model_cfg=None,
        llm_cfg=None,
    ):
        """Record per-stage model/config usage in memory. Flushed at finish()."""
        stage_type = (
            getattr(stage_cfg, "stage_type", "evaluator") if stage_cfg else None
        )

        model_entry = None
        if model_cfg is not None:
            model_entry = {
                "name": model_cfg.model_name,
                "type": model_cfg.model_type,
                "source": (
                    "stage_override"
                    if stage_cfg is not None and stage_cfg.model_cfg is not None
                    else "global"
                ),
            }

        llm_entry = None
        if llm_cfg is not None:
            llm_entry = {
                "task_name": llm_cfg.task_name,
                "template": llm_cfg.template,
                "parser": llm_cfg.parser,
                "source": (
                    "stage_override"
                    if stage_cfg is not None and stage_cfg.llm_cfg is not None
                    else "global"
                ),
            }

        stage_config_entry = None
        if stage_cfg is not None and getattr(stage_cfg, "config_override", None):
            stage_config_entry = normalize_config(stage_cfg.config_override)

        self._model_usage["stages"][stage_name] = {
            "stage_type": stage_type,
            "stage_config": stage_config_entry,
            "model": model_entry,
            "llm": llm_entry,
        }

    def _flush_model_usage(self):
        """Write accumulated model_usage to disk."""
        model_usage_path = self.exp_dir / "model_usage.json"
        model_usage_path.write_text(
            json.dumps(self._model_usage, indent=2),
            encoding="utf-8",
        )

        if self.tracker:
            self.tracker.log_artifact(model_usage_path, artifact_path="repro")

    # =================================================
    # Lifecycle
    # =================================================

    def finish(self):
        self._flush_model_usage()
        self._write_run_manifest()

        if self.tracker:
            self.tracker.finish()

    # =================================================
    # Checkpoints
    # =================================================

    def save_checkpoint(self, model, epoch: int):
        path = self.checkpoints.save(model, epoch)
        if self.tracker and path is not None:
            self.tracker.log_artifact(path, artifact_path="checkpoints")

    def load_latest_checkpoint(self, model):
        return self.checkpoints.load_latest(model)

    # =================================================
    # Metrics
    # =================================================

    def log_metric(self, name: str, step: int, value):
        self.metrics.log(name, step, value)
        if self.tracker:
            self.tracker.log_metric(name, value, step=step)

    # =================================================
    # Stage outputs
    # =================================================

    def save_stage_outputs(self, stage_name: str, metrics: dict, artifacts: dict):
        self.metrics.save_stage_metrics(stage_name, metrics)
        stage_dir = self.artifacts.save_stage_artifacts(stage_name, artifacts)

        if self.tracker:
            self.tracker.log_metrics(metrics, prefix=f"{stage_name}/")
            if stage_dir:
                self.tracker.log_artifact(
                    stage_dir, artifact_path=f"artifacts/{stage_name}"
                )

    def load_stage_artifacts(self, stage_name: str) -> dict:
        return self.artifacts.load_stage_artifacts(stage_name)

    # =================================================
    # Pipeline data
    # =================================================

    def save_pipeline_data(self, pipeline_data: PipelineDataStore):
        if not getattr(self.cfg.meta, "enable_pipeline_outputs", True):
            return
        if pipeline_data.is_empty():
            return
        save_json(pipeline_data.to_dict(), self.exp_dir / "pipeline_outputs.json")

    # =================================================
    # LLM diagnostics
    # =================================================

    def save_llm_stage_stats(self, stage_name: str, llm_stats):
        summary = llm_stats.summary()
        if summary.get("total_calls", 0) == 0:
            return

        path = self.exp_dir / "llm_stats" / f"{stage_name}.json"
        path.parent.mkdir(exist_ok=True)
        save_json(summary, path)

        if self.tracker:
            self.tracker.log_artifact(path, artifact_path="llm_stats")

    def save_parse_diagnostics(self, stage_name: str, parse_diagnostics):

        # --------------------------------------------------
        # GLOBAL ON/OFF SWITCH
        # --------------------------------------------------
        if not getattr(self.cfg.meta, "store_parse_diagnostics", False):
            return

        if not parse_diagnostics:
            return

        # ------------------------------------
        # STORAGE POLICY (filter -> cap)
        # ------------------------------------
        if getattr(self.cfg.meta, "store_only_failed_parses", False):
            parse_diagnostics = [
                d for d in parse_diagnostics if d.parsed_output is None
            ]

        if not parse_diagnostics:
            return

        max_diags = getattr(
            self.cfg.meta, "max_parse_diagnostics_per_stage", None
        )
        if max_diags is not None:
            parse_diagnostics = parse_diagnostics[:max_diags]

        if not parse_diagnostics:
            return

        # ------------------------------------
        # PERSIST
        # ------------------------------------
        diag_dir = self.exp_dir / "diagnostics" / "parse"
        diag_dir.mkdir(parents=True, exist_ok=True)

        path = diag_dir / f"{stage_name}.jsonl"

        with open(path, "a", encoding="utf-8") as f:
            for d in parse_diagnostics:
                f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")

        if self.tracker:
            self.tracker.log_artifact(path, artifact_path="diagnostics/parse")

    # =================================================
    # Final model
    # =================================================

    def save_final_model(self, model):
        final_dir = self.exp_dir / "final_model"
        final_dir.mkdir(exist_ok=True)
        model.save(final_dir)
        print(f"💾 Final model saved → {final_dir}")
        if self.tracker:
            self.tracker.log_artifact(final_dir, artifact_path="final_model")

    # =================================================
    # Run manifest
    # =================================================

    def _write_run_manifest(self):
        """
        Write a lightweight run manifest that indexes
        all top-level artifacts produced by this run.
        """

        manifest = {
            "run_id": self.cfg.meta.run_id,
            "experiment_name": self.cfg.meta.experiment_name,
            "combo_name": self.ctx.exp_dir.parent.name,
            "run_type": self.run_type,
            "paths": {},
        }

        # Known, canonical files (only add if they exist)
        candidates = {
            "model_usage": "model_usage.json",
            "pipeline_outputs": "pipeline_outputs.json",
            "evaluation_summary": "evaluation_summary.json",
            "config_used": "config_used.yaml",
            "environment": "environment.json",
        }

        for key, filename in candidates.items():
            path = self.exp_dir / filename
            if path.exists():
                manifest["paths"][key] = filename

        # Optional directories
        if (self.exp_dir / "artifacts").exists():
            manifest["paths"]["artifacts_dir"] = "artifacts"

        if (self.exp_dir / "checkpoints").exists():
            manifest["paths"]["checkpoints_dir"] = "checkpoints"

        # Write manifest
        manifest_path = self.exp_dir / "run_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        # Track it if tracking is enabled
        if self.tracker:
            self.tracker.log_artifact(manifest_path, artifact_path="repro")

    def write_pipeline_status(self, stage_names: list[str]):
        status = {
            "status": "success",
            "completed_stages": stage_names,
            "total_stages": len(stage_names),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }

        path = self.exp_dir / "pipeline_status.json"
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
