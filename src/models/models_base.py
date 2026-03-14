import time
from abc import ABC
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, ClassVar, Dict, Optional

from tqdm import tqdm

from src.config.config_classes import LLMConfig, MetaConfig, ModelConfig
from src.parsers.parser_base import BaseResponseParser
from src.prompts.prompts_base import PromptTemplate,PromptRenderer
from src.utils.llm_cache import LLMCache
from src.utils.parse_diagnostics import ParseDiagnostics
from src.models.backends.factory import build_backend


from typing import TypeVar, Type

T = TypeVar("T", bound="BaseModel")


class BaseModel(ABC):
    model_type: ClassVar[Optional[str]] = None

    def __init__(self, model_cfg: ModelConfig):
        self.model_cfg = model_cfg

    @classmethod
    def from_config(
        cls: Type[T],
        *,
        model_cfg: ModelConfig,
        llm_cfg=None,
        meta_cfg=None,
    ) -> T:
        return cls(model_cfg, llm_cfg, meta_cfg)  # type: ignore[arg-type]

    # --------------------------------------------------
    # Optional persistence hooks
    # --------------------------------------------------
    def load(self, path: str) -> None:
        """
        Optional: load model state from disk.
        Default is no-op.
        """
        return None

    def save(self, path: str) -> None:
        """
        Optional: save model state to disk.
        Default is no-op.
        """
        return None



# ============================================================
# LLM run statistics
# ============================================================
@dataclass
class LLMRunStats:
    # Global counters
    total_calls: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    retries: int = 0
    parse_success: int = 0
    parse_failure: int = 0
    parse_diagnostics: Dict[str, list] = field(
        default_factory=lambda: defaultdict(list)
    )
    per_parser: Dict[str, Dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )

    errors: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    failed_items: Dict[str, list] = field(default_factory=lambda: defaultdict(list))
    retry_exhausted_items: Dict[str, list] = field(
        default_factory=lambda: defaultdict(list)
    )

    # 🔒 internal lock (not part of dataclass state)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    # --------------------------------------------------
    # Public summary API
    # --------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        """
        Return a JSON-serializable summary of the LLM run.
        Safe to call after execution completes.
        """
        with self._lock:
            return {
                "total_calls": self.total_calls,
                "cache_hits": self.cache_hits,
                "llm_calls": self.llm_calls,
                "retries": self.retries,
                "parse_success": self.parse_success,
                "parse_failure": self.parse_failure,
                "per_parser": {
                    parser: dict(stats) for parser, stats in self.per_parser.items()
                },
                "errors": dict(self.errors),
                "failed_items": dict(self.failed_items),
                "retry_exhausted_items": dict(self.retry_exhausted_items),
            }

    # -----------------------------
    # Recording helpers (THREAD-SAFE)
    # -----------------------------
    def record_cache_hit(self):
        with self._lock:
            self.total_calls += 1
            self.cache_hits += 1

    def record_llm_call(self):
        with self._lock:
            self.total_calls += 1
            self.llm_calls += 1

    def record_retry(self):
        with self._lock:
            self.retries += 1

    def record_parse_success(self, parser_id: str):
        with self._lock:
            self.parse_success += 1
            self.per_parser[parser_id]["success"] += 1

    def record_parse_failure(self, parser_id: str):
        with self._lock:
            self.parse_failure += 1
            self.per_parser[parser_id]["failure"] += 1

    def record_parse_diagnostic(self, parser_id: str, diag):
        with self._lock:
            self.parse_diagnostics[parser_id].append(diag)

    def record_error(self, error_type: str):
        with self._lock:
            self.errors[error_type] += 1

    def record_failed_item(self, backend: str, item_id: str):
        with self._lock:
            self.failed_items[backend].append(item_id)

    def record_retry_exhausted(self, backend: str, item_id: str):
        with self._lock:
            self.retry_exhausted_items[backend].append(item_id)

    def reset(self):
        with self._lock:
            self.total_calls = 0
            self.cache_hits = 0
            self.llm_calls = 0
            self.retries = 0
            self.parse_success = 0
            self.parse_failure = 0
            self.errors.clear()
            self.failed_items.clear()
            self.retry_exhausted_items.clear()
            self.per_parser.clear()

# ============================================================
# LLM base model
# ============================================================
class LLMBaseModel(BaseModel, ABC):

    parser: Optional[BaseResponseParser]
    template: Optional[PromptTemplate]
    cache: Optional[LLMCache]

    def __init__(
        self,
        model_cfg: ModelConfig,
        llm_cfg: Optional[LLMConfig],
        meta_cfg: MetaConfig,
    ):
        super().__init__(model_cfg)

        self.llm_cfg = llm_cfg
        self.meta_cfg = meta_cfg

        self.llm_stats = LLMRunStats()
        self.cache = None
        self.backend = build_backend(self.model_cfg)

    # --------------------------------------------------
    # Core execution (single LLM call with cache + retries)
    # --------------------------------------------------
    def _execute_llm_call(
        self,
        *,
        prompt: str,
        parser_fields: Dict[str, Any],
        max_retries: int,
        prompt_version: str,
        dataset_id: Optional[str] = None,
        run_metadata: Optional[Dict[str, Any]] = None,
        item_id: Optional[str] = None,
        image_b64: Optional[str] = None,
        mime_type: Optional[str] = None,
        max_tokens: Optional[int] = None,
        template_str: Optional[str] = None,
    ):
        if self.parser is None:
            raise RuntimeError("Parser not initialized on model")

        parser_id = getattr(self.parser, "cache_id", self.parser.__class__.__name__)
        backend_name = self.backend.name

        # --------------------------------------------------
        # Explicit-slot requirement
        # --------------------------------------------------
        requested_nbr = getattr(self.meta_cfg, "prompt_nbr", None)
        if requested_nbr is None:
            raise ValueError(
                "prompt_nbr must be set. This system operates in explicit-slot mode only."
            )

        # --------------------------------------------------
        # Cache setup + lookup
        # --------------------------------------------------
        cache_key: Optional[str] = None
        cache_dataset_id: Optional[str] = None

        if self.cache is not None:
            if dataset_id is None:
                raise ValueError("dataset_id must be provided when cache is enabled")

            cache_dataset_id = dataset_id

            cache_key = self.cache.make_key(
                backend=backend_name,
                prompt=prompt,
                model=self.model_cfg.model_name,
                temperature=self.model_cfg.temperature,
                parser_id=parser_id,
                prompt_version=prompt_version,
                image_b64=image_b64,
            )

            cached = self.cache.get_one(
                key=cache_key,
                prompt_nbr=requested_nbr,
                dataset_id=cache_dataset_id,
                model_id=self.model_cfg.model_name,
                parser_id=parser_id,
                prompt_version=prompt_version,
            )

            if cached is not None:
                self.llm_stats.record_cache_hit()
                return cached

        last_raw = ""

        # --------------------------------------------------
        # LLM call + retries
        # --------------------------------------------------
        for attempt in range(max_retries + 1):

            parsed = None
            used_fallback = False
            error = None

            try:
                self.llm_stats.record_llm_call()

                if image_b64 is not None:
                    effective_mime_type = mime_type or "image/jpeg"
                    raw = self.backend.generate_with_image(
                        prompt=prompt,
                        image_b64=image_b64,
                        mime_type=effective_mime_type,
                        max_tokens=max_tokens,
                    )
                else:
                    raw = self.backend.generate(prompt)
                last_raw = raw or ""

                try:
                    parsed, used_fallback = self.parser.parse_with_logging(
                        last_raw.strip(),
                        fields=parser_fields,
                        entry_meta={
                            "backend": backend_name,
                            "item_id": item_id,
                            "dataset_id": cache_dataset_id,
                            "parser_id": parser_id,
                            "prompt_version": prompt_version,
                            "attempt": attempt,
                        },
                        template_str=template_str,
                    )
                except Exception as e:
                    error = str(e)

                # ------------------------------------------
                # Parse diagnostics (optional)
                # ------------------------------------------
                if getattr(self.meta_cfg, "store_parse_diagnostics", False):
                    self.llm_stats.record_parse_diagnostic(
                        parser_id,
                        ParseDiagnostics(
                            parser_id=parser_id,
                            backend=backend_name,
                            item_id=item_id,
                            attempt=attempt,
                            prompt_version=str(prompt_version),
                            raw_response=last_raw,
                            parsed_output=parsed,
                            error=error,
                            used_fallback=used_fallback,
                        ),
                    )

                if parsed:
                    self.llm_stats.record_parse_success(parser_id)

                    if self.cache and cache_key:
                        assert cache_dataset_id is not None

                        existing = self.cache.get_all(
                            key=cache_key,
                            dataset_id=cache_dataset_id,
                            model_id=self.model_cfg.model_name,
                            parser_id=parser_id,
                            prompt_version=prompt_version,
                        )

                        if requested_nbr in existing:
                            self.llm_stats.record_cache_hit()
                            return existing[requested_nbr]

                        save_raw = getattr(self.meta_cfg, "save_raw", True)

                        self.cache.set(
                            key=cache_key,
                            value=parsed,
                            prompt_nbr=requested_nbr,
                            dataset_id=cache_dataset_id,
                            model_id=self.model_cfg.model_name,
                            parser_id=parser_id,
                            prompt_version=prompt_version,
                            raw=last_raw if save_raw else None,
                            meta=run_metadata,
                        )

                    return parsed

                self.llm_stats.record_parse_failure(parser_id)

            except Exception as e:
                error_type = type(e).__name__
                msg = str(e).lower()

                if "rate limit" in msg or "429" in msg:
                    error_type = "rate_limit"
                elif "timeout" in msg:
                    error_type = "timeout"
                elif "connection" in msg:
                    error_type = "connection"
                elif "server error" in msg or "5xx" in msg:
                    error_type = "server_error"

                self.llm_stats.record_error(f"{backend_name}:{error_type}")
                print(f"⚠️ {backend_name} error [{error_type}]: {e}")

            if attempt < max_retries:
                self.llm_stats.record_retry()
                time.sleep(0.5)

        # --------------------------------------------------
        # Final failure (non-fatal)
        # --------------------------------------------------
        self.llm_stats.record_error(f"{backend_name}:retries_exhausted")

        if item_id is not None:
            self.llm_stats.record_retry_exhausted(backend_name, str(item_id))
            self.llm_stats.record_failed_item(backend_name, str(item_id))

        print(
            f"\n❌ FINAL FAILURE "
            f"(backend={backend_name}, item_id={item_id}, attempts={max_retries + 1})"
        )
        print("---- RAW MODEL OUTPUT ----")
        print(last_raw)
        print("---- END RAW OUTPUT ----\n")

        return {
            "error": "could not process further",
            "raw": last_raw,
        }

    # --------------------------------------------------
    # Public API: single task
    # --------------------------------------------------
    def run_llm_call(self, **fields):
        parser = self.parser
        if parser is None:
            raise RuntimeError("Parser not initialized on model")
        template = self.template
        if template is None:
            raise RuntimeError("Prompt template not initialized on model")

        # Extract reserved vision/execution keys before template rendering
        image_b64 = fields.pop("image_b64", None)
        mime_type = fields.pop("mime_type", None)
        max_tokens = fields.pop("max_tokens", None)

        # 1) Parser pre-processing
        fields = parser.prepare_fields(fields)

        # 2) Render prompt
        prompt = PromptRenderer.render(template, fields)

        # 3) Execute
        return self._execute_llm_call(
            prompt=prompt,
            parser_fields=dict(fields),
            max_retries=self.meta_cfg.max_retries,
            prompt_version=template.version,
            item_id=fields.get("item_id"),
            dataset_id=fields.get("dataset_id"),
            run_metadata=fields.get("run_metadata"),
            image_b64=image_b64,
            mime_type=mime_type,
            max_tokens=max_tokens,
            template_str=template.template_str,
        )

    # --------------------------------------------------
    # Dataset execution
    # --------------------------------------------------
    def _run_tasks(
        self,
        *,
        tasks,
        worker_fn,
        max_workers: int,
        desc: str,
    ):
        results = [None] * len(tasks)
        pbar = tqdm(total=len(tasks), desc=desc)
        lock = Lock()

        def wrapped_worker(pos, task):
            result = worker_fn(task)
            with lock:
                pbar.update(1)
            return pos, result

        try:
            if max_workers <= 1:
                for pos, task in enumerate(tasks):
                    results[pos] = worker_fn(task)
                    pbar.update(1)
                return results

            tqdm.write(f"🧵 LLM execution: multithreaded (workers={max_workers})")

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(wrapped_worker, pos, task)
                    for pos, task in enumerate(tasks)
                ]
                for f in as_completed(futures):
                    pos, result = f.result()
                    results[pos] = result

            return results
        finally:
            pbar.close()

    def run_llm_tasks(self, *, tasks: list[dict], desc: str):
        requested = getattr(self.meta_cfg, "max_workers", 1)
        backend_limit = getattr(self.backend, "max_safe_workers", None)

        max_workers = (
            min(requested, backend_limit)
            if backend_limit is not None
            else requested
        )

        return self._run_tasks(
            tasks=tasks,
            worker_fn=lambda task: self.run_llm_call(**task),
            max_workers=max_workers,
            desc=desc,
        )
