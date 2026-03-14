import json
from src.data_split_strategies.split_strategy_registry import register_split_strategy
from src.data_split_strategies.split_strategy_base import SplitStrategy


@register_split_strategy("train_test")
class StratifiedSplit(SplitStrategy):
    def __init__(self, test_size=0.2, random_state=42, persist_path=None):
        self.test_size = test_size
        self.random_state = random_state
        self.persist_path = persist_path

    def apply(self, dataset):
        from sklearn.model_selection import train_test_split

        ids = dataset.ids
        labels = dataset.argument_labels

        if self.persist_path and self.persist_path.exists():
            return json.loads(self.persist_path.read_text())

        stratify = [self._to_single_label(lbl) for lbl in labels]
        use_stratify = stratify if len(set(stratify)) > 1 else None

        train_ids, test_ids = train_test_split(
            ids,
            test_size=self.test_size,
            random_state=self.random_state,
            shuffle=True,
            stratify=use_stratify,
        )

        result = {
            "train_ids": list(train_ids),
            "test_ids": list(test_ids),
        }

        if self.persist_path:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            self.persist_path.write_text(json.dumps(result, indent=2))

        return result


@register_split_strategy("train_dev_test")
class StratifiedTrainDevTestSplit(SplitStrategy):
    """Three-way split: Train / Dev / Test (returns IDs)"""

    def __init__(self, dev_size=0.1, test_size=0.1, random_state=42, persist_path=None):
        self.dev_size = dev_size
        self.test_size = test_size
        self.random_state = random_state
        self.persist_path = persist_path

    def apply(self, dataset):
        from sklearn.model_selection import train_test_split

        ids = dataset.ids
        labels = dataset.argument_labels

        if self.persist_path and self.persist_path.exists():
            with open(self.persist_path, "r") as f:
                return json.load(f)

        idx = list(range(len(ids)))
        stratify = [self._to_single_label(lbl) for lbl in labels]
        use_stratify = stratify if len(set(stratify)) > 1 else None

        interim_size = self.dev_size + self.test_size

        train_idx, interim_idx = train_test_split(
            idx,
            test_size=interim_size,
            random_state=self.random_state,
            shuffle=True,
            stratify=use_stratify,
        )

        rel_test_size = self.test_size / interim_size

        dev_idx, test_idx = train_test_split(
            interim_idx,
            test_size=rel_test_size,
            random_state=self.random_state,
            shuffle=True,
            stratify=[stratify[i] for i in interim_idx]
            if use_stratify is not None
            else None,
        )

        result = {
            "train_ids": [ids[i] for i in train_idx],
            "dev_ids": [ids[i] for i in dev_idx],
            "test_ids": [ids[i] for i in test_idx],
        }

        if self.persist_path:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.persist_path, "w") as f:
                json.dump(result, f, indent=2)

        return result
