# src/models/backends/openai_backend.py
import os
from openai import OpenAI
from src.models.backends.backends_base import LLMBackend

class OpenAIBackend(LLMBackend):
    name = "openai"

    def __init__(self, model_name: str, temperature: float = 1):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing OPENAI_API_KEY")

        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature

        # Upper bound for concurrent requests; actual concurrency is
        # min(meta_cfg.max_workers, max_safe_workers).
        self.max_safe_workers = 40

    def generate(self, prompt: str) -> str:
        kwargs = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
        }

        if self.temperature is not None and self.temperature != 1:
            kwargs["temperature"] = self.temperature

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    def generate_with_image(
        self,
        prompt: str,
        image_b64: str,
        mime_type: str = "image/jpeg",
        max_tokens: int | None = None,
    ) -> str:
        kwargs = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{image_b64}",
                            },
                        },
                    ],
                }
            ],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""
