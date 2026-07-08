import os
import yaml
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional


class SourceConfig(BaseModel):
    name: str
    enabled: bool = True
    type: str = "wiki"
    base_url: str
    start_pages: List[str] = Field(default_factory=list)
    max_pages: int = 100


class ResearchConfig(BaseModel):
    interval_hours: int = 6
    sources: List[SourceConfig] = Field(default_factory=list)


class KnowledgeBaseConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 128
    vector_db_path: str = "data/kb/vectors.sqlite"
    documents_path: str = "data/kb/documents"


class TrainingConfig(BaseModel):
    enabled: bool = True
    min_new_examples: int = 50
    interval_hours: int = 24
    base_model: str = "HuggingFaceTB/SmolLM-360M"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_target_modules: Optional[List[str]] = None
    learning_rate: float = 2.0e-4
    max_seq_length: int = 2048
    num_train_epochs: int = 1
    max_steps: int = 500
    chunk_size: int = 50
    training_db_path: str = "data/training.db"
    state_file: str = "data/training_state.json"
    checkpoint_status_file: str = "data/training_status.json"
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_training_minutes: int = 0
    require_gpu: bool = True
    use_gpu: bool = True
    pause_while_processes: List[str] = Field(default_factory=list)


class AutonomousConfig(BaseModel):
    enabled: bool = False
    interval_minutes: int = 5
    topics_per_cycle: int = 3
    train_every_n_cycles: int = 3


class ResourceLimitsConfig(BaseModel):
    max_cpu_percent: int = 80
    max_ram_gb: float = 12.0
    api_process_cores: int = 0
    crawler_threads: int = 8
    torch_threads: int = 12
    process_priority: str = "below_normal"


class LauncherConfig(BaseModel):
    model_output_dir: str = "data/models"
    feedback_path: str = "data/feedback.jsonl"


class AppConfig(BaseModel):
    name: str = "BuildMC AI"
    data_dir: str = "data"
    log_level: str = "INFO"


class Config(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    knowledge_base: KnowledgeBaseConfig = Field(default_factory=KnowledgeBaseConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    autonomous: AutonomousConfig = Field(default_factory=AutonomousConfig)
    resources: ResourceLimitsConfig = Field(default_factory=ResourceLimitsConfig)
    launcher: LauncherConfig = Field(default_factory=LauncherConfig)


_CONFIG: Optional[Config] = None


def load_config(path: str = "config.yaml") -> Config:
    global _CONFIG
    if _CONFIG is not None:
        return _CONFIG

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path.absolute()}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    _CONFIG = Config(**raw)
    return _CONFIG


def get_data_dir() -> Path:
    cfg = load_config()
    data_dir = Path(cfg.app.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
