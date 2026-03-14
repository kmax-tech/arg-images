import json

from src.parsers.parser_registry import register_parser
from src.parsers.parser_base import BaseResponseParser


def _collect_tree_nodes(node, all_nodes, leaf_nodes):
    """Recursively collect all node labels and leaf labels from a tree."""
    if isinstance(node, dict):
        for key, children in node.items():
            all_nodes.add(key)
            _collect_tree_nodes(children, all_nodes, leaf_nodes)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, str):
                all_nodes.add(item)
                leaf_nodes.add(item)
            elif isinstance(item, dict):
                _collect_tree_nodes(item, all_nodes, leaf_nodes)
    elif isinstance(node, str):
        all_nodes.add(node)
        leaf_nodes.add(node)


@register_parser("flat_aspects")
class FlatAspectParser(BaseResponseParser):
    cache_id = "flat_aspects_v1"
    OUTPUT_REQUIRED = ["aspects"]
    OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "aspects": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["aspects"],
    }

    def extract_fields_from_record(self, record: dict) -> dict:
        return {
            "argument": record["claim"]
        }

    def parse(self, response_str: str, fields=None):
        import json

        obj = json.loads(response_str)

        aspects = obj.get("aspects")
        if not isinstance(aspects, list):
            return None

        return {
            "aspects": [a.strip() for a in aspects if isinstance(a, str)]
        }


@register_parser("aspect_generation_flat")
class AspectGenerationFlatParser(BaseResponseParser):
    cache_id = "aspect_generation_flat_v1"
    OUTPUT_REQUIRED = ["aspects"]
    OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "aspects": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["aspects"],
    }

    def extract_fields_from_record(self, record: dict) -> dict:
        return {
            "topic": record["topic"],
            "claim": record["claim"],
        }

    def parse(self, response_str: str, fields=None):
        import json

        obj = json.loads(response_str)

        aspects = obj.get("aspects")
        if not isinstance(aspects, list):
            return None

        aspects = [a.strip() for a in aspects if isinstance(a, str) and a.strip()]
        if not aspects:
            return None

        # Reject responses that echo template field names instead of real content
        _TEMPLATE_ARTIFACTS = {"topic", "claim", "aspect", "text", "..."}
        if any(a.lower() in _TEMPLATE_ARTIFACTS for a in aspects):
            return None

        return {"aspects": aspects}


@register_parser("hierarchical_aspects")
class HierarchicalAspectParser(BaseResponseParser):
    cache_id = "hierarchical_aspects_v1"
    OUTPUT_REQUIRED = ["root", "tree"]
    OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "root": {"type": "string"},
            "tree": {"type": "object"},
        },
        "required": ["root", "tree"],
    }

    def extract_fields_from_record(self, record: dict) -> dict:
        return {
            "argument": record["claim"],
            "max_depth": record.get("max_depth", 2),
        }

    def parse(self, response_str: str, fields=None):
        import json

        obj = json.loads(response_str)

        if "root" not in obj or "tree" not in obj:
            return None

        all_nodes = set()
        leaf_nodes = set()
        _collect_tree_nodes(obj["tree"], all_nodes, leaf_nodes)

        return {
            "root": obj["root"],
            "tree": obj["tree"],
            "aspects": sorted(all_nodes),
            "leaf_aspects": sorted(leaf_nodes),
        }


@register_parser("aspect_generation_hierarchical")
class AspectGenerationHierarchicalParser(BaseResponseParser):
    cache_id = "aspect_generation_hierarchical_v1"
    OUTPUT_REQUIRED = ["root", "tree"]
    OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "root": {"type": "string"},
            "tree": {"type": "object"},
        },
        "required": ["root", "tree"],
    }

    def extract_fields_from_record(self, record: dict) -> dict:
        return {
            "topic": record["topic"],
            "claim": record["claim"],
        }

    def parse(self, response_str: str, fields=None):
        import json

        obj = json.loads(response_str)

        if "root" not in obj or "tree" not in obj:
            return None

        all_nodes = set()
        leaf_nodes = set()
        _collect_tree_nodes(obj["tree"], all_nodes, leaf_nodes)

        return {
            "root": obj["root"],
            "tree": obj["tree"],
            "aspects": sorted(all_nodes),
            "leaf_aspects": sorted(leaf_nodes),
        }


@register_parser("aspect_detection")
class AspectDetectionParser(BaseResponseParser):
    cache_id = "aspect_detection_v1"
    OUTPUT_REQUIRED = ["score"]
    OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "score": {"type": "integer"},
            "reasoning": {"type": "string"},
        },
        "required": ["score"],
    }

    def extract_fields_from_record(self, record: dict) -> dict:
        return {
            "claim": record["claim"],
        }

    def parse(self, response_str: str, fields=None):
        import json

        obj = json.loads(response_str)

        score = obj.get("score")
        if score not in (1, 2, 3):
            return None

        return {
            "score": score,
            "reasoning": obj.get("reasoning", ""),
        }


@register_parser("aspect_ranking")
class AspectRankingParser(BaseResponseParser):
    cache_id = "aspect_ranking_v1"
    OUTPUT_REQUIRED = ["ranked_aspects"]
    OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "ranked_aspects": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["ranked_aspects"],
    }

    def extract_fields_from_record(self, record: dict) -> dict:
        claim = record.get("claim", "")

        # Find aspects from derived.<any_task>.aspects
        aspects = []
        derived = record.get("derived", {})
        for task_name, task_output in derived.items():
            if isinstance(task_output, dict) and "aspects" in task_output:
                aspects = task_output["aspects"]
                break

        return {
            "claim": claim,
            "aspects": json.dumps(aspects),
        }

    def parse(self, response_str: str, fields=None):
        obj = json.loads(response_str)

        ranked = obj.get("ranked_aspects")
        if not isinstance(ranked, list):
            return None

        return {
            "ranked_aspects": [a.strip() for a in ranked if isinstance(a, str)]
        }


@register_parser("image_description")
class ImageDescriptionParser(BaseResponseParser):
    cache_id = "image_description_v1"
    OUTPUT_REQUIRED = ["description"]
    OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "description": {"type": "string"},
        },
        "required": ["description"],
    }

    def extract_fields_from_record(self, record: dict) -> dict:
        return {
            "claim": record["claim"],
        }

    def parse(self, response_str: str, fields=None):
        import json

        obj = json.loads(response_str)

        description = obj.get("description")
        if not description or not isinstance(description, str):
            return None

        return {
            "description": description,
        }
