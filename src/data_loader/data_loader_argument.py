import json
from pathlib import Path

from src.config.config_classes import DataConfig
from src.data_loader.data_loader_base import ArgumentDataset, BaseDataLoader
from src.data_loader.data_loader_registry import register_dataset


@register_dataset("argument")
class ArgumentDataLoader(BaseDataLoader):
    """
    Generic argumentation dataset loader.

    - label_info_path is OPTIONAL
    - If provided and exists → labels are loaded & validated
    - If missing → dataset loads without labels (notification only)
    """

    def load(self, cfg: DataConfig) -> ArgumentDataset:

        # ----------------------------------------
        # Dataset path
        # ----------------------------------------
        data_path = getattr(cfg, "dataset_path", None)
        if not data_path:
            raise ValueError("❌ dataset_path must be provided.")

        data_path = Path(data_path)

        print(f"📥 Loading JSON dataset from: {data_path}")

        if data_path.suffix != ".jsonl":
            raise ValueError("❌ Only JSONL datasets are supported.")

        # ----------------------------------------
        # Load dataset entries
        # ----------------------------------------
        ids = []
        texts = []
        argument_labels_raw = []
        components = []

        with open(data_path, "r") as f:
            for line in f:
                obj = json.loads(line)

                if "id" not in obj:
                    raise ValueError("❌ Each JSONL entry must contain an 'id' field.")

                ids.append(str(obj["id"]))
                texts.append(obj.get("argument") or obj.get("text"))
                argument_labels_raw.append(obj.get("argument_labels"))
                components.append(obj.get("components", []))

        # ----------------------------------------
        # OPTIONAL: Load label mapping file
        # ----------------------------------------
        label_info_path = getattr(cfg, "label_info_path", None)

        has_labels = False
        argument_label2id = None
        argument_id2label = None
        component_label2id = None
        component_id2label = None

        if label_info_path:
            label_info_path = Path(label_info_path)
            if label_info_path.exists():
                print(f"📄 Using label mapping: {label_info_path}")

                with open(label_info_path, "r") as f:
                    mapping = json.load(f)

                argument_label2id = mapping.get("argument_label2id", {})
                argument_id2label = {v: k for k, v in argument_label2id.items()}

                component_label2id = mapping.get("component_label2id", {})
                component_id2label = {v: k for k, v in component_label2id.items()}

                has_labels = True
            else:
                print(
                    f"⚠️ label_info_path does not exist: {label_info_path}. "
                    "Proceeding without labels."
                )
        else:
            print("ℹ️ No label_info_path provided. Proceeding without labels.")

        # ----------------------------------------
        # Encode argument labels (if available)
        # ----------------------------------------
        argument_labels = None

        if has_labels and any(argument_labels_raw):
            assert argument_label2id is not None  # type narrowing
            argument_labels = []

            for raw in argument_labels_raw:
                if raw is None:
                    argument_labels.append(None)
                    continue

                label_string = raw[0]
                if label_string not in argument_label2id:
                    raise ValueError(
                        f"❌ Unknown argument label '{label_string}'. "
                        f"Allowed: {list(argument_label2id.keys())}"
                    )

                argument_labels.append([argument_label2id[label_string]])

        # ----------------------------------------
        # Validate component labels (if available)
        # ----------------------------------------
        if has_labels:
            assert component_label2id is not None  # type narrowing

            for sample in components:
                for comp in sample:
                    label = comp.get("type")
                    if label and label not in component_label2id:
                        raise ValueError(
                            f"❌ Unknown component label '{label}'. "
                            f"Allowed: {list(component_label2id.keys())}"
                        )

        # ----------------------------------------
        # Build dataset
        # ----------------------------------------
        dataset = ArgumentDataset(
            ids=ids,
            texts=texts,
            argument_labels=argument_labels,
            components=components,
            argument_label2id=argument_label2id,
            argument_id2label=argument_id2label,
            component_label2id=component_label2id,
            component_id2label=component_id2label,
        )

        dataset.cache_id = data_path.stem

        print("📊 Dataset loaded successfully.")
        return dataset
