"""Small adapters using the LiteLLM SDK through our configured proxy."""

from typing import Any, Protocol

import litellm
import numpy as np


class Generator(Protocol):
    def generate(self, system: str, prompt: str) -> str: ...


def proxy_options(base_url: str, model: str, api_key: str, timeout: float = 60) -> dict[str, Any]:
    """Route SDK calls to proxy aliases; keep retries in the proxy configuration."""
    return {
        "model": f"litellm_proxy/{model}",
        "api_base": base_url.rstrip("/"),
        "api_key": api_key or "not-needed",
        "timeout": timeout,
        "num_retries": 0,
        "max_retries": 0,
    }


class LiteLLMGenerator:
    def __init__(self, base_url: str, model: str, api_key: str = ""):
        self.options = proxy_options(base_url, model, api_key)

    def generate(self, system: str, prompt: str) -> str:
        response = litellm.completion(
            **self.options,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            # Reasoning models spend this budget on both reasoning and visible JSON.
            max_tokens=2000,
            temperature=0,
            seed=42,
        )
        if response.choices[0].finish_reason == "length":
            raise ValueError("Retrieval preparation reached the model token limit")
        text = response.choices[0].message.content
        if not isinstance(text, str) or not text.strip() or len(text) > 8000:
            raise ValueError("HyDE model returned an empty or oversized document")
        return text.strip()


class LiteLLMEncoder:
    def __init__(self, base_url: str, model: str, api_key: str = ""):
        # Include the configured endpoint: identical aliases can denote different models.
        # Change the model alias when changing model versions behind the proxy.
        self.model_id = f"{base_url.rstrip('/')}::{model}"
        self.options = proxy_options(base_url, model, api_key)

    def encode(self, texts: list[str]) -> np.ndarray:
        # Let the provider return its native numeric vectors; Ollama rejects encoding_format.
        response = litellm.embedding(**self.options, input=texts)
        data = sorted(response.data, key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise ValueError("Embedding response indices do not match the input")
        return np.asarray([item["embedding"] for item in data], dtype=float)
