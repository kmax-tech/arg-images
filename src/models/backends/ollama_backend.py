# src/models/backends/ollama_backend.py
import os
import ollama
from threading import Lock
from src.models.backends.backends_base import LLMBackend


class OllamaBackend(LLMBackend):
    """
    Ollama backend adapter.

    Responsibilities:
    - Server discovery
    - Model availability checks
    - Model pulling
    - Thread-safe round-robin client selection
    """

    name = "ollama"

    def __init__(self, model_name: str, temperature: float = 0.7, server_urls: list[str] | None = None):
        self.model_name = model_name
        self.temperature = temperature

        # --------------------------------------------------
        # Resolve server URLs
        # --------------------------------------------------
        if server_urls is None:
            raw = os.getenv("OLLAMA_SERVER")
            if not raw:
                raise ValueError(
                    "Missing Ollama server address (env OLLAMA_SERVER)."
                )
            server_urls = [s.strip() for s in raw.split(",") if s.strip()]

        if not server_urls:
            raise ValueError("No valid Ollama server URLs found.")

        self.server_urls = server_urls

        # --------------------------------------------------
        # Thread-safe round-robin state
        # --------------------------------------------------
        self._idx = 0
        self._lock = Lock()

        # --------------------------------------------------
        # Ensure model is available on all servers
        # --------------------------------------------------
        self._ensure_model_pulled()

        # --------------------------------------------------
        # Backend concurrency hint (optional)
        # --------------------------------------------------
        self.max_safe_workers = len(self.server_urls)

    # --------------------------------------------------
    # Client management
    # --------------------------------------------------
    def _next_client(self) -> ollama.Client:
        with self._lock:
            url = self.server_urls[self._idx]
            self._idx = (self._idx + 1) % len(self.server_urls)
        return ollama.Client(host=url, timeout=5)

    # --------------------------------------------------
    # Model availability
    # --------------------------------------------------
    def _is_model_pulled(self, client: ollama.Client) -> bool:
        models = client.list().get("models", [])
        return any(m.model == self.model_name for m in models)

    def _ensure_model_pulled(self):
        for url in self.server_urls:
            client = ollama.Client(host=url)

            if self._is_model_pulled(client):
                continue

            print(f"[Ollama] Pulling model '{self.model_name}' on {url}...")
            client.pull(self.model_name)
            print(f"[Ollama] Model '{self.model_name}' pulled on {url}")

        print(f"[Ollama] Model '{self.model_name}' verified on all servers.")

    # --------------------------------------------------
    # Backend API
    # --------------------------------------------------
    def generate(self, prompt: str) -> str:
        client = self._next_client()
        resp = client.generate(
            model=self.model_name,
            prompt=prompt,
            options={"temperature": self.temperature},
        )
        return resp.get("response", "") or ""

    def generate_with_image(
        self,
        prompt: str,
        image_b64: str,
        mime_type: str = "image/jpeg",
        max_tokens: int | None = None,
    ) -> str:
        client = self._next_client()
        resp = client.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_b64],
                }
            ],
            options={"temperature": self.temperature},
        )
        message = resp.get("message", {})
        return message.get("content", "") or ""
