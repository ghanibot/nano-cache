import os
import numpy as np
from nano_cache.embedders.base import BaseEmbedder


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model: str = "text-embedding-3-small", api_key_env: str = "OPENAI_API_KEY", base_url: str | None = None) -> None:
        try:
            import openai
        except ImportError:
            raise ImportError("openai not installed. Run: pip install nano-cache[openai]")
        kwargs: dict = {"api_key": os.environ.get(api_key_env, "")}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = openai.OpenAI(**kwargs)
        self._model = model

    def embed(self, text: str) -> np.ndarray:
        resp = self._client.embeddings.create(input=text, model=self._model)
        vec = resp.data[0].embedding
        arr = np.array(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 0 else arr

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        resp = self._client.embeddings.create(input=texts, model=self._model)
        results = []
        for item in sorted(resp.data, key=lambda x: x.index):
            arr = np.array(item.embedding, dtype=np.float32)
            norm = np.linalg.norm(arr)
            results.append(arr / norm if norm > 0 else arr)
        return results
