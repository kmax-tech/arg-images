import sys
from pathlib import Path
from hydra import initialize, compose

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.main_pipeline import dictcfg_to_appcfg, run_pipeline
from src.bootstrap import load_all
from src.config.config_classes import AppConfig, PipelineStageConfig, ModelConfig
from src.utils.config_utils import load_named_config

import src.config.schema  # noqa: F401


# Register all plugins
load_all()


# --------------------------------------------------
# USER SETTINGS
# --------------------------------------------------
INPUT_JSONL = Path("data/derived/image_annotations_merged.jsonl")
CANONICAL_ARGUMENTS_JSONL = Path("data/canonical/arguments_canonical.jsonl")
OUTPUT_ROOT = Path("output/clip_embeddings_similarity")

CLIP_MODEL_CARD = "clip_vit_b32"  # config/model/<name>.yaml
BASE_IMAGE_DIR = "data/runs-submitted"
ASPECTS_FIELD = "canonical_aspects"
TEAM = None   # set to None to process all teams


def main():
    clip_cfg = load_named_config(CLIP_MODEL_CARD, "model", ModelConfig)
    clip_model_name = clip_cfg.clip_model_name or clip_cfg.model_name or "ViT-B/32"
    clip_device = clip_cfg.clip_device or "cpu"

    print(
        f"🚀 Running CLIP Embeddings + Similarity | card={CLIP_MODEL_CARD} | "
        f"model={clip_model_name} | device={clip_device} | team={TEAM}"
    )

    # 1. Base Config (Hydra defaults)
    with initialize(config_path="../config", version_base="1.3"):
        cfg_dict = compose(
            config_name="config",
            overrides=[
                "meta.experiment_name=clip_embeddings",
                "meta.run_group=clip_embeddings",
            ],
        )

    cfg: AppConfig = dictcfg_to_appcfg(cfg_dict)

    # --------------------------------------------------
    # 2. Data (Unified pipeline)
    # --------------------------------------------------
    cfg.data.mode = "file"
    cfg.data.file_path = str(INPUT_JSONL)

    # No global model needed for these stages
    cfg.model = None
    cfg.llm = None

    # --------------------------------------------------
    # 3. Pipeline Stages
    # --------------------------------------------------
    clip_embed_config = {
        "clip_model_name": clip_model_name,
        "device": clip_device,
        "base_image_dir": BASE_IMAGE_DIR,
        "canonical_arguments_path": str(CANONICAL_ARGUMENTS_JSONL),
        "aspects_field": ASPECTS_FIELD,
        "text_field": "claim",  # encode claim text → enables claim-image similarity
    }
    if TEAM:
        clip_embed_config["team"] = TEAM

    clip_sim_config = {
        "clip_model_name": clip_model_name,
        "device": clip_device,
        "aspects_field": ASPECTS_FIELD,
    }

    cfg.pipeline.stages = [
        PipelineStageConfig(
            eval_name="compute_clip_embeddings",
            stage_type="clip_embeddings",
            config_override=clip_embed_config,
        ),
        PipelineStageConfig(
            eval_name="clip_aspect_similarity",
            stage_type="clip_aspect_similarity",
            depends_on=["compute_clip_embeddings"],
            config_override=clip_sim_config,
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
