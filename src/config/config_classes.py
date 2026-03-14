import uuid
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


# --------------------------------------------------------
# Dataset Configuration
# --------------------------------------------------------
@dataclass
class DataConfig:

    data_loader: str = "argument"
    dataset_path: str = "default_dataset"
    data_name: str = "default_name"
    label_info_path: str = ""
    split_id: str = "debug_all"
    split_dir: str = "split"

    # Unified input config
    mode: str = "dataset"  # dataset | file
    file_path: Optional[str] = None

    # Label maps (populated post-loading)
    argument_label2id: Optional[Dict[str, int]] = None
    component_label2id: Optional[Dict[str, int]] = None


# --------------------------------------------------------
# Model Configuration
# --------------------------------------------------------
@dataclass
class ModelConfig:
    model_type: str = "llm"  # python class to instantiate
    backend: str = ""  # ollama | openai | vllm | hf
    model_name: str = ""  # llama3.2 | gpt-5-nano | mistral
    model_dir: Optional[str] = None

    temperature: float = 1.0
    fewshot: bool = False

    # Image Generation
    image_size: str = "1024x1024"
    num_images: int = 1

    # CLIP / multimodal embedding cards
    clip_model_name: str = ""
    clip_device: str = "cpu"

    # Optional for non-LLM models
    num_labels: int = 0


# --------------------------------------------------------
# LLM Configuration
# --------------------------------------------------------
@dataclass
class LLMConfig:
    task_name: str = ""
    template: str = ""
    parser: str = ""


# --------------------------------------------------------
# Training Configuration
# --------------------------------------------------------
@dataclass
class TrainingConfig:
    batch_size: int = 8
    num_epochs: int = 3
    learning_rate: float = 2e-5
    checkpoint_interval: int = 1
    save_model: bool = True


# --------------------------------------------------------
# Tracking Configuration
# --------------------------------------------------------
@dataclass
class TrackingConfig:
    enable_mlflow: bool = False
    enable_wandb: bool = False

    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment: str = ""

    wandb_project: str = ""
    wandb_entity: Optional[str] = None
    wandb_mode: str = "offline"  # online | offline | disabled


# --------------------------------------------------------
# Pipeline Stage Configuration
# --------------------------------------------------------
@dataclass
class PipelineStageConfig:
    eval_name: str
    stage_type: str = "evaluator"
    # Raw config names from YAML
    model: str | None = None
    llm: str | None = None

    # Stage-local configuration override (e.g., hyperparameters)
    config_override: dict | None = None

    # DAG + runtime requirements
    depends_on: list[str] | None = None
    required_inputs: list[str] | None = None

    # -------------------------------
    # RESOLVED OBJECTS (filled later)
    # -------------------------------
    model_cfg: Optional["ModelConfig"] = None
    llm_cfg: Optional["LLMConfig"] = None


# --------------------------------------------------------
# Eval Configuration
# --------------------------------------------------------


@dataclass
class PipelineConfig:
    stages: List[PipelineStageConfig] = field(default_factory=list)


# --------------------------------------------------------
# Meta Config
# --------------------------------------------------------
@dataclass
class MetaConfig:
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = ""
    run_name: str = ""
    run_group: str = "default"
    experiment_name: str = ""
    enable_cache: bool = True
    cache_dir: str = "data/cache/llm"
    prompt_nbr: int = 1
    max_workers: int = 1
    max_retries: int = 10
    save_raw: bool = True
    store_parse_diagnostics: bool = True
    store_only_failed_parses: bool = True
    enable_pipeline_outputs: bool = True


# --------------------------------------------------------
# Top-level Config
# --------------------------------------------------------
@dataclass
class AppConfig:
    meta: MetaConfig = field(default_factory=MetaConfig)

    output_dir: str = "output"
    overwrite_existing: bool = False

    stage: str = ""
    random_state: int = 42
    model: Optional[ModelConfig] = field(
        default_factory=ModelConfig
    )  # can be none for pure enrichment in the pipeline
    llm: Optional[LLMConfig] = None
    data: DataConfig = field(default_factory=DataConfig)

    # Unified Pipeline Config
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    training: TrainingConfig = field(default_factory=TrainingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def to_dict(self) -> dict:
        """Convert config (with nested dataclasses) into a pure dictionary."""
        return asdict(self)
