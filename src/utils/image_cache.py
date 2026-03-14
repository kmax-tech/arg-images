"""
File-based cache for generated images.

Layout:
    <cache_dir>/<model_name>/<image_size>/<prompt_nbr>/<argument_id>-<rank><ext>

prompt_nbr mirrors the LLM cache slot concept: multiple independent generation
runs on the same argument are stored separately under different prompt_nbr values.

Cache hit:  file exists → copy to output path, skip API call
Cache miss: call API → save to output path → store copy in cache

To clear all:         rm -rf data/cache/image/
To clear one model:   rm -rf data/cache/image/gpt-image-1/
To clear one run:     rm -rf data/cache/image/gpt-image-1/1024x1024/1/
"""
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional


class ImageCache:

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)

    def _cache_path(
        self,
        model_name: str,
        image_size: str,
        prompt_nbr: int,
        argument_id: str,
        rank: int,
        ext: str,
    ) -> Path:
        safe_model = model_name.replace("/", "_")
        return self.cache_dir / safe_model / image_size / str(prompt_nbr) / f"{argument_id}-{rank}{ext}"

    def get(
        self,
        model_name: str,
        image_size: str,
        prompt_nbr: int,
        argument_id: str,
        rank: int,
        ext: str,
    ) -> Optional[Path]:
        """Return cached image path if it exists, else None."""
        p = self._cache_path(model_name, image_size, prompt_nbr, argument_id, rank, ext)
        return p if p.exists() else None

    def store(
        self,
        model_name: str,
        image_size: str,
        prompt_nbr: int,
        argument_id: str,
        rank: int,
        ext: str,
        source_path: Path,
    ) -> Path:
        """Atomically copy an image into the cache. Returns cache path.

        Writes to a temp file first then renames, so a killed process never
        leaves a partial file that would be mistaken for a valid cache entry.
        """
        p = self._cache_path(model_name, image_size, prompt_nbr, argument_id, rank, ext)
        p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=p.parent, delete=False, suffix=ext) as tmp:
            tmp_path = Path(tmp.name)
        try:
            shutil.copy2(source_path, tmp_path)
            os.replace(tmp_path, p)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return p

    def copy_to(self, cached_path: Path, dest: Path) -> None:
        """Copy a cached image to the output destination."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached_path, dest)
