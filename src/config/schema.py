from hydra.core.config_store import ConfigStore
from src.config.config_classes import AppConfig

cs = ConfigStore.instance()
cs.store(name="app_schema", node=AppConfig)