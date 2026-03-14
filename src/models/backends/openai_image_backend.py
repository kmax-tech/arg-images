import os
from typing import Any, cast
from openai import OpenAI
from src.models.backends.backends_base import LLMBackend

class OpenAIImageBackend(LLMBackend):
    name = "openai_image"

    def __init__(self, model_name: str, size: str = "1024x1024",
                 quality: str | None = None):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing OPENAI_API_KEY")

        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.size = size
        self.quality = quality
        
        # Image generation is rate-limited and expensive
        self.max_safe_workers = 5

    def generate(self, prompt: str) -> str:
        """Generates an image and returns the base64 string."""
        try:
            kwargs: dict[str, Any] = {
                "model":  self.model_name,
                "prompt": prompt,
                "size":   cast(Any, self.size),
                "n":      1,
            }
            # gpt-image-* models dropped response_format and always return b64_json.
            # DALL-E 2/3 default to URL responses, so they need it set explicitly.
            if not self.model_name.startswith("gpt-image-"):
                kwargs["response_format"] = "b64_json"

            if self.quality:
                kwargs["quality"] = cast(Any, self.quality)

            response = self.client.images.generate(**kwargs)

            if not response.data:
                return ""

            b64 = response.data[0].b64_json
            if not b64:
                return ""

            return b64
        except Exception as e:
            print(f"⚠️ OpenAI Image Gen Error: {e}")
            raise e
