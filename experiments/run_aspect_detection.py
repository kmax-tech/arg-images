from pathlib import Path
from hydra import initialize, compose
from src.main_pipeline import dictcfg_to_appcfg, run_pipeline
from src.bootstrap import load_all
from src.config.config_classes import AppConfig, PipelineStageConfig

import src.config.schema  # noqa: F401

# Register all plugins
load_all()

# --------------------------------------------------
# USER SETTINGS
# --------------------------------------------------
INPUT_JSONL = Path("data/derived/image_annotations_merged.jsonl")
CANONICAL_ARGUMENTS_JSONL = Path("data/canonical/arguments_canonical.jsonl")
OUTPUT_ROOT = Path("output/aspect_detection")
MODEL_CONFIG = "ollama_llava"
ASPECTS_FIELD = "canonical_aspects"
BASE_IMAGE_DIR = "data/runs-submitted"
TEAM = None  # set to None to run all teams


def main():
    print(
        "[AspectDetection] "
        f"model={MODEL_CONFIG} | aspects_field={ASPECTS_FIELD} | team={TEAM}"
    )

    # 1. Base Config (Hydra defaults)
    with initialize(config_path="../config", version_base="1.3"):
        cfg_dict = compose(
            config_name="config",
            overrides=[
                "meta.experiment_name=aspect_detection",
                "meta.run_group=aspect_detection",
            ],
        )

    cfg: AppConfig = dictcfg_to_appcfg(cfg_dict)

    # --------------------------------------------------
    # 2. Data (Unified pipeline)
    # --------------------------------------------------
    cfg.data.mode = "file"
    cfg.data.file_path = str(INPUT_JSONL)

    # Stage-specific model config is used.
    cfg.model = None
    cfg.llm = None

    # --------------------------------------------------
    # 3. Pipeline Stage
    # --------------------------------------------------
    stage_config = {
        "aspects_field": ASPECTS_FIELD,
        "base_image_dir": BASE_IMAGE_DIR,
        "canonical_arguments_path": str(CANONICAL_ARGUMENTS_JSONL),
        "max_tokens": 300,
        "team": TEAM,
    }

    cfg.pipeline.stages = [
        PipelineStageConfig(
            eval_name="aspect_detection",
            stage_type="aspect_detection",
            model=MODEL_CONFIG,
            llm="aspect_detection",
            config_override=stage_config,
        )
    ]

    # --------------------------------------------------
    # 4. Output
    # --------------------------------------------------
    cfg.output_dir = str(OUTPUT_ROOT)

    # --------------------------------------------------
    # 5. Run
    # --------------------------------------------------
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
