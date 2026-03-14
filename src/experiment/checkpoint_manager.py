# src/experiment/checkpoint_manager.py
from pathlib import Path
from datetime import datetime

from src.utils.serialization import save_json


class CheckpointManager:
    def __init__(self, ckpt_dir: Path):
        self.dir = ckpt_dir

    def save(self, model, epoch: int):
        self.dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = self.dir / f"epoch_{epoch}.pt"
        model.save(ckpt_path)

        meta = {
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        save_json(meta, ckpt_path.with_suffix(".json"))

        print(f"💾 Saved checkpoint: {ckpt_path}")
        return ckpt_path

    def latest(self):
        if not self.dir.exists():
            return None
        ckpts = list(self.dir.glob("epoch_*.pt"))
        if not ckpts:
            return None
        return max(ckpts, key=lambda p: p.stat().st_mtime)

    def load_latest(self, model):
        ckpt = self.latest()
        if ckpt:
            model.load(ckpt)
            print(f"🔄 Loaded checkpoint: {ckpt}")
        return ckpt
