# src/utils/llm_cache.py

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional


class LLMCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # One lock per shard file (keyed by string path)
        self._meta_lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def _get_lock(self, path: str) -> threading.Lock:
        with self._meta_lock:
            if path not in self._locks:
                self._locks[path] = threading.Lock()
            return self._locks[path]

    # --------------------------------------------------
    # Key = prompt identity (NOT answer identity)
    # --------------------------------------------------
    def make_key(
        self,
        *,
        backend: str,
        prompt: str,
        model: str,
        temperature: float,
        parser_id: str,
        prompt_version: str | int = "v1",
        image_b64: str | None = None,
    ) -> str:
        payload = {
            "backend": backend,
            "prompt": prompt,
            "model": model,
            "temperature": temperature,
            "parser": parser_id,
            "prompt_version": prompt_version,
        }
        if image_b64 is not None:
            payload["image_hash"] = hashlib.sha256(image_b64.encode("utf-8")).hexdigest()
        raw = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # --------------------------------------------------
    # Path resolution (dataset + model aware)
    # --------------------------------------------------
    def _path(
        self,
        *,
        key: str,
        dataset_id: str,
        model_id: str,
        parser_id: str,
        prompt_version: str | int,
    ) -> Path:
        shard = key[:2]
        return (
            self.cache_dir
            / dataset_id
            / model_id
            / parser_id
            / str(prompt_version)
            / f"{shard}.json"
        )

    # --------------------------------------------------
    # Atomic JSON write (crash-safe)
    # --------------------------------------------------
    def _atomic_write_json(self, path: Path, data: dict):
        path.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as tmp:
            json.dump(data, tmp, indent=2, ensure_ascii=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)

        # Atomic replace (POSIX + Windows)
        os.replace(tmp_path, path)

    # --------------------------------------------------
    # Read API (explicit-slot only)
    # --------------------------------------------------
    def get_one(
        self,
        *,
        key: str,
        prompt_nbr: int,
        dataset_id: str,
        model_id: str,
        parser_id: str,
        prompt_version: str | int,
    ) -> Optional[Any]:
        path = self._path(
            key=key,
            dataset_id=dataset_id,
            model_id=model_id,
            parser_id=parser_id,
            prompt_version=prompt_version,
        )

        if not path.exists():
            return None

        lock = self._get_lock(str(path))
        with lock:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None

            entries = data.get("entries")
            if not isinstance(entries, dict):
                return None

            entry = entries.get(key)
            if not entry:
                return None

            return entry.get("answers", {}).get(str(prompt_nbr))

    def get_all(
        self,
        *,
        key: str,
        dataset_id: str,
        model_id: str,
        parser_id: str,
        prompt_version: str | int,
    ) -> Dict[int, Any]:
        path = self._path(
            key=key,
            dataset_id=dataset_id,
            model_id=model_id,
            parser_id=parser_id,
            prompt_version=prompt_version,
        )

        if not path.exists():
            return {}

        lock = self._get_lock(str(path))
        with lock:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}

            entries = data.get("entries", {})
            entry = entries.get(key, {})
            answers = entry.get("answers", {})
            return {int(k): v for k, v in answers.items()}

    # --------------------------------------------------
    # Write API (explicit slot, no overwrite)
    # --------------------------------------------------
    def set(
        self,
        *,
        key: str,
        value: Any,
        prompt_nbr: int,
        dataset_id: str,
        model_id: str,
        parser_id: str,
        prompt_version: str | int,
        raw: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ):
        path = self._path(
            key=key,
            dataset_id=dataset_id,
            model_id=model_id,
            parser_id=parser_id,
            prompt_version=prompt_version,
        )
        path.parent.mkdir(parents=True, exist_ok=True)

        lock = self._get_lock(str(path))
        with lock:
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    # Recover by starting fresh shard
                    data = {"entries": {}}
            else:
                data = {"entries": {}}

            entries = data.setdefault("entries", {})
            entry = entries.setdefault(
                key,
                {
                    "answers": {},
                    "raw": {},
                    "meta": {},
                },
            )

            slot = str(prompt_nbr)
            if slot in entry["answers"]:
                # Another thread/process already wrote it
                return

            entry["answers"][slot] = value

            if raw is not None:
                entry["raw"][slot] = raw

            if meta:
                entry["meta"].update(meta)

            self._atomic_write_json(path, data)


# --------------------------------------------------
# Cache merge utilities
# --------------------------------------------------

def merge_llm_caches(cache_a: Path, cache_b: Path) -> None:
    """
    Merge cache B into cache A (A wins — existing entries are never overwritten).
    Safe to re-run multiple times.
    """
    if not cache_a.exists() or not cache_a.is_dir():
        raise ValueError(f"Cache A does not exist: {cache_a}")
    if not cache_b.exists() or not cache_b.is_dir():
        raise ValueError(f"Cache B does not exist: {cache_b}")
    if cache_a.resolve() == cache_b.resolve():
        raise ValueError("Cache A and B must be different directories")

    import shutil
    for b_shard in cache_b.rglob("*.json"):
        rel = b_shard.relative_to(cache_b)
        a_shard = cache_a / rel
        if not a_shard.exists():
            a_shard.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(b_shard, a_shard)
            continue
        _merge_shard(a_shard, b_shard)


def _merge_shard(a_path: Path, b_path: Path) -> None:
    try:
        a_data = json.loads(a_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise RuntimeError(f"Failed to read JSON: {a_path}") from e
    try:
        b_data = json.loads(b_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise RuntimeError(f"Failed to read JSON: {b_path}") from e

    a_entries: Dict[str, Any] = a_data.setdefault("entries", {})
    b_entries: Dict[str, Any] = b_data.get("entries", {})
    changed = False

    for key, b_entry in b_entries.items():
        if key not in a_entries:
            a_entries[key] = b_entry
            changed = True
            continue
        a_entry = a_entries[key]
        for slot, value in b_entry.get("answers", {}).items():
            if slot not in a_entry.setdefault("answers", {}):
                a_entry["answers"][slot] = value
                changed = True
        for slot, raw in b_entry.get("raw", {}).items():
            if slot not in a_entry.setdefault("raw", {}):
                a_entry["raw"][slot] = raw
                changed = True
        for k, v in b_entry.get("meta", {}).items():
            if k not in a_entry.setdefault("meta", {}):
                a_entry["meta"][k] = v
                changed = True

    if changed:
        a_path.write_text(
            json.dumps(a_data, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Merge two LLM cache directories (A \u2190 B)")
    parser.add_argument("cache_a", type=Path, help="Destination cache (source of truth)")
    parser.add_argument("cache_b", type=Path, help="Source cache to merge from")
    args = parser.parse_args()
    merge_llm_caches(args.cache_a, args.cache_b)
    print("Cache merge completed successfully.")
