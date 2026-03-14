from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from src.config.config_classes import DataConfig
from typing import Dict, List, ClassVar, Optional

@dataclass
class ArgumentDataset:
    
    # -----------------------------------------------------
    # NON-DEFAULT FIELDS (must come first)
    # ----------------------------------------------------

    # Stable IDs (required)
    ids: List[str]
    # All arguments (raw texts)
    texts: List[str]

    # -----------------------------------------------------
    # OPTIONAL LABEL DICTIONARIES
    # (None = no labels used, loader will fill them)
    # -----------------------------------------------------
    argument_label2id: Optional[Dict[str, int]] = None
    argument_id2label: Optional[Dict[int, str]] = None

    component_label2id: Optional[Dict[str, int]] = None
    component_id2label: Optional[Dict[int, str]] = None

    # -----------------------------------------------------
    # OPTIONAL DATA (default empty lists)
    # -----------------------------------------------------
    # Argument-level labels (multi-label), optional
    argument_labels: Optional[List[List[int]]] = None

    # Component-level annotations, optional
    # Example: components[i] = [{"text": "...", "type": "premise"}]
    components: List[List[Dict]] = field(default_factory=list)

    # Dataset splits
    train_idx: List[int] = field(default_factory=list)
    dev_idx: List[int] = field(default_factory=list)
    test_idx: List[int] = field(default_factory=list)

    # Canonical dataset identifier for caching (set by loader)
    cache_id: Optional[str] = None

    def __len__(self) -> int:
        return len(self.texts)

    # Extra data storage for enrichment (aligned with ids)
    # extra_data[i] = {"derived": ...}
    extra_data: List[Dict] = field(default_factory=list)

    def __post_init__(self):
        if not self.argument_label2id:
            self.argument_label2id = None
            self.argument_id2label = None

        if not self.component_label2id:
            self.component_label2id = None
            self.component_id2label = None

        if self.argument_labels is not None and self.argument_label2id is None:
            raise ValueError(
                "argument_labels provided but argument_label2id is None."
            )
            
        # Initialize extra_data if empty
        if not self.extra_data and self.ids:
            self.extra_data = [{} for _ in self.ids]

    def to_records(self) -> List[Dict]:
        """Convert dataset to list of dictionaries for pipeline stages."""
        records = []
        for i, uid in enumerate(self.ids):
            rec = {
                "id": uid,
                "text": self.texts[i],
            }
            if self.components and i < len(self.components):
                rec["components"] = self.components[i]
            
            if self.extra_data and i < len(self.extra_data):
                rec.update(self.extra_data[i])
                
            records.append(rec)
        return records
        
    def update_from_records(self, records: List[Dict]):
        """Update dataset fields from enriched records."""
        # Assumes alignment or ID matching. 
        # For simplicity, if lengths match, assumes alignment.
        if len(records) != len(self.ids):
             # Fallback to ID map
             rec_map = {str(r.get("id")): r for r in records}
             for i, uid in enumerate(self.ids):
                 if str(uid) in rec_map:
                     r = rec_map[str(uid)]
                     # Update extra_data
                     # keys not in standard fields go to extra_data
                     standard = {"id", "text", "components"}
                     for k, v in r.items():
                         if k not in standard:
                             self.extra_data[i][k] = v
        else:
             # Direct update
             for i, r in enumerate(records):
                 standard = {"id", "text", "components"}
                 for k, v in r.items():
                     if k not in standard:
                         self.extra_data[i][k] = v


class BaseDataLoader(ABC):
    dataset_name: ClassVar[Optional[str]] = None

    @abstractmethod
    def load(self, cfg: DataConfig) -> ArgumentDataset:
        pass
