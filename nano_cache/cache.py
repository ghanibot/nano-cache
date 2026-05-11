from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Any
from nano_cache.config import CacheConfig, load_config
from nano_cache.store import CacheStore
from nano_cache.embedders import get_embedder


@dataclass
class CacheResult:
    hit: bool
    response: str
    similarity: float = 0.0
    entry_id: int = 0
    model: str = ""


class Cache:
    """
    Semantic LLM response cache.

    2-door usage:
      Door 1 — direct Python API (standalone)
      Door 2 — wrap any LLM call function via cache.wrap()
    """

    def __init__(self, config: CacheConfig | None = None, config_path: str | None = None) -> None:
        self._cfg = config or load_config(config_path)
        self._store = CacheStore(
            path=self._cfg.store.path,
            max_entries=self._cfg.store.max_entries,
            ttl_seconds=self._cfg.store.ttl_seconds,
        )
        self._embedder = get_embedder(self._cfg.embedder)
        self._threshold = self._cfg.similarity_threshold

    # ── Door 1: Direct API ────────────────────────────────────────────────────

    def get(self, query: str, model: str = "") -> CacheResult:
        """Search cache. Returns hit=True + response if found above threshold."""
        if not self._cfg.enabled:
            return CacheResult(hit=False, response="")
        vec = self._embedder.embed(query)
        results = self._store.search(vec, model=model, top_k=1)
        if results and results[0]["similarity"] >= self._threshold:
            r = results[0]
            self._store.record_hit(r["id"])
            return CacheResult(
                hit=True,
                response=r["response"],
                similarity=r["similarity"],
                entry_id=r["id"],
                model=r["model"],
            )
        return CacheResult(hit=False, response="", similarity=results[0]["similarity"] if results else 0.0)

    def set(self, query: str, response: str, model: str = "", provider: str = "") -> int:
        """Store a query-response pair in the cache."""
        vec = self._embedder.embed(query)
        return self._store.save(query, response, vec, model=model, provider=provider)

    # ── Door 2: Wrap any LLM call ────────────────────────────────────────────

    def wrap(self, fn: Callable[..., str], query: str, model: str = "", provider: str = "", **kwargs: Any) -> tuple[str, bool]:
        """
        Call fn(query, **kwargs) but check cache first.
        Returns (response, cache_hit).

        Example:
            response, hit = cache.wrap(my_llm_call, "What is Python?", model="claude-haiku")
        """
        result = self.get(query, model=model)
        if result.hit:
            return result.response, True
        response = fn(query, **kwargs)
        self.set(query, response, model=model, provider=provider)
        return response, False

    def stats(self) -> dict:
        return self._store.stats()

    def clear(self, model: str = "") -> int:
        return self._store.clear(model=model)

    def export(self, path: str) -> int:
        return self._store.export(path)
