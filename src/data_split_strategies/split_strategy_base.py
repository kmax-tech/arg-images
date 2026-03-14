from typing import ClassVar, Optional


class SplitStrategy:
    strategy_name: ClassVar[Optional[str]] = None
    
    """Interface for split strategies."""
    def apply(self, labels):
        raise NotImplementedError
    
    @staticmethod
    def _to_single_label(lbl):
        if lbl is None:
            return -1
        if isinstance(lbl, list):
            return lbl[0] if len(lbl) > 0 else -1
        return lbl
