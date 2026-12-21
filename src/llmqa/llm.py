"""Small client for a local Ollama server: schema-constrained output, retries, disk cache."""
import hashlib
import json
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, model: str = "qwen2.5:3b", host: str = "http://localhost:11434",
                 cache_dir: Path | None = Path(".cache"), retries: int = 2,
                 max_tokens: int = 900, context: int = 4096):
        self.model, self.host, self.cache_dir, self.retries = model, host, cache_dir, retries
        self.max_tokens, self.context = max_tokens, context
        self.http = httpx.Client(timeout=180)

    def ask(self, prompt: str, schema: type[T], temperature: float = 0.0) -> T:
        error: Exception | None = None
        for attempt in range(self.retries + 1):
            body = {
                "model": self.model, "stream": False, "format": schema.model_json_schema(),
                "messages": [{"role": "user", "content": prompt}], "keep_alive": "2m",
                # A new seed per attempt, so a retry is not the same failure again.
                "options": {"temperature": temperature, "seed": attempt, "num_ctx": self.context,
                            "num_predict": self.max_tokens},
            }
            path = self._cache_path(body)
            if path and path.exists():
                return schema.model_validate_json(path.read_text())
            try:
                response = self.http.post(f"{self.host}/api/chat", json=body)
                response.raise_for_status()
                result = schema.model_validate_json(response.json()["message"]["content"])
            except httpx.ConnectError as e:
                raise LLMError(f"Cannot reach Ollama at {self.host}. Start it with: ollama serve") from e
            except (httpx.HTTPError, ValidationError, KeyError) as e:
                error = e
                continue
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(result.model_dump_json())
            return result
        raise LLMError(f"No valid response after {self.retries + 1} attempts: {error}")

    def _cache_path(self, body: dict) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{key}.json"
