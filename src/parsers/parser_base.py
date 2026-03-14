import json

import json_repair
from typing import Optional, List, Dict, Any


class BaseResponseParser:
    """
    Flexible base class for all parsers.

    Responsibilities:
    - extract_fields_from_dataset(): pull required fields from dataset
    - prepare_fields(): modify fields before template rendering
    - prepare_prompt(): modify final prompt text
    - parse(): convert LLM output to structured result
    """

    # Identifier used for caching (must be overridden by subclasses)
    cache_id: str = "base"
    parser_type: str = ""
    # Required dataset field names (e.g. ["claim", "premise"])
    INPUT_REQUIRED:  List[str] = []

    # Required JSON keys in the LLM output (e.g. ["labels"])
    OUTPUT_REQUIRED: List[str] = []

    # Optional JSON Schema for schema-guided repair via json_repair.
    # When set, repair_json uses it to coerce types and fill defaults.
    OUTPUT_SCHEMA: Optional[Dict[str, Any]] = None

    # ============================================================
    # Dataset → Fields
    # ============================================================
    def extract_fields_from_dataset(self, dataset, idx) -> Dict[str, Any]:
        """
        Every parser must override this.

        Should extract and return a dict of fields to be used
        inside the prompt template, e.g.:

        return {
            "claim": ...,
            "evidence": ...,
            "allowed_labels": ...
        }
        """
        raise NotImplementedError

    def extract_fields_from_record(self, record: dict) -> dict:
        """
        Extract prompt fields from a canonical dataset record.
        Used for LLM enrichment.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support record-level extraction"
        )

    # ============================================================
    # Field Pre-processing (before template rendering)
    # ============================================================
    def prepare_fields(self, fields: Dict[str, Any]) -> Dict[str, Any]:
        """
        Allow the parser to clean/modify/inject values.
        Example: lowercase labels, validate fields, add defaults, etc.
        """
        return fields


    # ============================================================
    # JSON Repair
    # ============================================================
    @classmethod
    def repair_json(cls, response_str: str) -> str:
        """Repair malformed JSON from LLM output using json_repair.

        Handles: missing/extra quotes, unescaped characters, control characters,
        markdown fences, truncated output, misplaced commas, and more.

        When OUTPUT_SCHEMA is defined on the parser, uses schema-guided repair
        to coerce types, fill missing required fields, and drop disallowed keys.

        Returns a valid JSON string ready for json.loads().
        """
        kwargs: dict = {"ensure_ascii": False}
        if cls.OUTPUT_SCHEMA is not None:
            kwargs["schema"] = cls.OUTPUT_SCHEMA
        repaired = json_repair.repair_json(response_str, **kwargs)
        if isinstance(repaired, str):
            return repaired
        if isinstance(repaired, tuple):
            repaired = repaired[0]
        return json.dumps(repaired, ensure_ascii=False)

    # ============================================================
    # Output Parsing
    # ============================================================
    def parse(self, response_str: str, fields: Optional[Dict[str, Any]] = None):
        """
        Convert raw LLM response into structured Python data.

        Must be implemented by subclasses.
        """
        raise NotImplementedError



    # ============================================================
    # Safe Parse Wrapper (with failure logging)
    # ============================================================
    def parse_with_logging(
        self,
        response_str: str,
        *,
        fields: Optional[Dict[str, Any]] = None,
        entry_meta: Optional[Dict[str, Any]] = None,
        template_str: Optional[str] = None,
    ):

        used_fallback = False
        response_str = self.repair_json(response_str)

        try:
            result = self.parse(response_str, fields)
        except Exception as e:
            print(f"[EXCEPTION][{self.__class__.__name__}] {e}")
            self._log_failed_entry(response_str, fields, entry_meta)
            raise

        if result is not None and template_str is not None:
            if self._is_template_example(result, template_str):
                print(f"[ERROR][{self.__class__.__name__}] Parse returned template example verbatim")
                self._log_failed_entry(response_str, fields, entry_meta)
                result = None

        if result is None:
            print(f"[ERROR][{self.__class__.__name__}] Parse returned None")
            self._log_failed_entry(response_str, fields, entry_meta)

        return result, used_fallback

    def _is_template_example(self, result: dict, template_str: str) -> bool:
        """Return True if result matches the example JSON embedded in the template."""
        try:
            repaired = json_repair.repair_json(template_str, ensure_ascii=False)
            example = json.loads(repaired) if isinstance(repaired, str) else repaired
            if not isinstance(example, dict):
                return False
            # Compare each key: if all values in result match the template example, it's a copy
            for key, template_val in example.items():
                result_val = result.get(key)
                if result_val is None:
                    continue
                if isinstance(template_val, list) and isinstance(result_val, list):
                    if sorted(str(v) for v in result_val) == sorted(str(v) for v in template_val):
                        return True
        except Exception:
            pass
        return False

    # ============================================================
    # Failure Logger
    # ============================================================
    def _log_failed_entry(
        self,
        response_str: str,
        fields: Optional[Dict[str, Any]],
        entry_meta: Optional[Dict[str, Any]],
    ):
        print("\n" + "=" * 80)
        print("PARSER FAILURE")
        print(f"Parser: {self.__class__.__name__}")
        print(f"Cache ID: {self.cache_id}")

        if entry_meta:
            print("\nEntry Metadata:")
            for k, v in entry_meta.items():
                print(f"  {k}: {v}")

        if fields:
            print("\nPrompt Fields:")
            try:
                print(json.dumps(fields, indent=2, ensure_ascii=False))
            except Exception:
                print(fields)

        print("\nRAW LLM OUTPUT:")
        print("-" * 80)
        print(response_str)
        print("-" * 80)

        print("=" * 80 + "\n")

    def _log_fallback(self, reason: str):
        print(f"[INFO][{self.__class__.__name__}] Fallback used: {reason}")
