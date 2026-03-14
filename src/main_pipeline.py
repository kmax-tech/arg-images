from dotenv import load_dotenv
from omegaconf import OmegaConf
from typing import cast

from src.config.config_classes import AppConfig
from src.pipeline.executor import PipelineExecutor
from src.experiment.experiment_manager import ExperimentManager
from src.utils.run_utils import make_run_context
from src.data_loader.data_loader_registry import load_dataset
from src.utils.run_utils import add_metadata, add_run_name
from src.utils.config_utils import resolve_pipeline_stages
from src.utils.serialization import save_json

# Load env variables
load_dotenv(override=True)

def dictcfg_to_appcfg(cfg_dictcfg) -> AppConfig:
    base = OmegaConf.structured(AppConfig())
    merged = OmegaConf.merge(base, cfg_dictcfg)
    cfg_obj = cast(
        AppConfig,
        OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(AppConfig()), merged)),
    )
    return cfg_obj

def run_pipeline(cfg: AppConfig):
    # 1. Setup Context
    add_metadata(cfg)
    add_run_name(cfg)

    # Use experiment name for tracking project if not set
    if not cfg.tracking.wandb_project:
        cfg.tracking.wandb_project = cfg.meta.experiment_name

    ctx = make_run_context(
        cfg,
        run_type="pipeline",
        group=cfg.meta.run_group,
    )
    
    ctx.exp_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"▶ RUN: {ctx.run_name}")
    print(f"▶ Output: {ctx.exp_dir}")

    # 2. Load Dataset
    # Unified Data Loading Logic
    data = []
    
    # Check for new unified config fields, fallback to legacy if missing
    data_mode = getattr(cfg.data, "mode", "dataset")
    
    if data_mode == "dataset":
        print(f"📚 Loading standard dataset: {cfg.data.dataset_path} ({cfg.data.split_id})")
        try:
            data = load_dataset(cfg.data)
            print(f"✅ Loaded {len(data)} items")
        except Exception as e:
             # Fallback for empty/manual pipelines
             print(f"⚠️ Could not load dataset via registry: {e}")
             print("   (If this pipeline starts with data ingestion, this is expected)")
             data = []

    elif data_mode == "file":
        # Direct file loading (JSONL/JSON) for enrichment
        file_path = getattr(cfg.data, "file_path", None)
        if not file_path:
             print("⚠️ Data mode is 'file' but 'file_path' is not set.")
        else:
             print(f"📂 Loading file: {file_path}")
             from src.utils.serialization import load_jsonl, load_json
             import pathlib
             
             fp = pathlib.Path(file_path)
             if not fp.exists():
                 raise FileNotFoundError(f"Input file not found: {fp}")
                 
             if fp.suffix == ".jsonl":
                 data = load_jsonl(fp)
             elif fp.suffix == ".json":
                 data = load_json(fp)
             else:
                 raise ValueError(f"Unsupported file format: {fp.suffix}")
                 
             print(f"✅ Loaded {len(data)} items from file")
    
    else:
        print(f"⚠️ Unknown data mode: '{data_mode}'. Starting successfully with empty data.")

    # 3. Resolve Configs
    # Resolve stages
    cfg.pipeline.stages = resolve_pipeline_stages(cfg.pipeline)
    
    # 4. Initialize Experiment Manager
    exp = ExperimentManager(cfg, ctx)

    # 5. Execute Pipeline
    executor = PipelineExecutor(
        cfg=cfg,
        exp=exp,
        data=data,
    )
    
    all_metrics = executor.run()
    
    # 6. Save Summary
    save_json(all_metrics, exp.exp_dir / "pipeline_summary.json")
    if exp.tracker:
        exp.tracker.log_artifact(
            exp.exp_dir / "pipeline_summary.json",
            artifact_path="summary",
        )

    print(f"🏁 Pipeline complete → {exp.exp_dir}")
    exp.finish()
    return exp.exp_dir

if __name__ == "__main__":
    # Example usage for testing
    pass
