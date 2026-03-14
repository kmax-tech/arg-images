# src/data_loader/data_loader_registry.py

from typing import Dict, Type, List
from warnings import warn
from pathlib import Path

from src.config.config_classes import DataConfig
from src.data_split_strategies.split_manager import SplitManager
from src.data_loader.data_loader_base import BaseDataLoader, ArgumentDataset


class DataLoaderRegistry:
    """
    Registry for dataset loader classes.

    Data loaders register themselves via @register_dataset("name")
    when their module is imported.
    """

    def __init__(self):
        self._registry: Dict[str, Type[BaseDataLoader]] = {}

    def register(self, name: str):
        def decorator(cls: Type[BaseDataLoader]):
            if not issubclass(cls, BaseDataLoader):
                raise TypeError(
                    f"Data loader '{cls.__name__}' must inherit from BaseDataLoader"
                )

            if name in self._registry:
                raise ValueError(
                    f"Duplicate dataset registration: '{name}'"
                )

            self._registry[name] = cls
            cls.dataset_name = name  # optional metadata
            return cls

        return decorator

    def get(self, name: str) -> Type[BaseDataLoader]:
        try:
            return self._registry[name]
        except KeyError as e:
            raise ValueError(
                f"❌ Unknown data_loader: '{name}'. "
                f"Available loaders: {self.available()}"
            ) from e

    def available(self) -> List[str]:
        return sorted(self._registry.keys())


# ------------------------------------------------------------------
# Singleton
# ------------------------------------------------------------------

DATA_LOADER_REGISTRY = DataLoaderRegistry()
register_dataset = DATA_LOADER_REGISTRY.register


# ------------------------------------------------------------------
# Public helpers
# ------------------------------------------------------------------

def load_dataset(data_cfg: DataConfig) -> ArgumentDataset:
    """
    Load a dataset using the configured data loader and apply splits.
    Assumes `src.data_loader` has already been imported.
    """
    loader_cls = DATA_LOADER_REGISTRY.get(data_cfg.data_loader)
    loader = loader_cls()

    dataset: ArgumentDataset = loader.load(data_cfg)

    if not data_cfg.split_id:
        raise ValueError(
            "data.split_id must be set. "
            "Use the 'debug_all' split for full-dataset runs."
        )

    # --------------------------------------------------
    # Special-case: debug_all
    # --------------------------------------------------
    if data_cfg.split_id == "debug_all":
        n = len(dataset)
        all_idx = list(range(n))

        dataset.train_idx = all_idx
        dataset.dev_idx = all_idx
        dataset.test_idx = all_idx

        warn(
            "Using 'debug_all' split: train/dev/test all contain the full dataset. "
            "This should only be used for debugging."
        )
        return dataset

    # --------------------------------------------------
    # Normal path: persisted split
    # --------------------------------------------------
    split_mgr = SplitManager(Path(data_cfg.split_dir))
    split = split_mgr.load(data_cfg.split_id, dataset=dataset)

    dataset.train_idx = split.get("train_idx", [])
    dataset.dev_idx = split.get("dev_idx", [])
    dataset.test_idx = split.get("test_idx", [])

    if (
        dataset.train_idx
        and dataset.test_idx
        and set(dataset.train_idx) == set(dataset.test_idx)
    ):
        warn(
            f"Train and test splits are identical (split_id={data_cfg.split_id}). "
            "This is usually intended only for debugging."
        )

    return dataset
