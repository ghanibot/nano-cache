from __future__ import annotations
from pathlib import Path
import yaml
from pydantic import BaseModel, Field


class EmbedderConfig(BaseModel):
    provider: str = "local"               # local | openai | proxy
    model: str = "all-MiniLM-L6-v2"      # local model or openai model
    api_key_env: str = "OPENAI_API_KEY"
    proxy_url: str = "http://localhost:8765"  # nano-proxy URL


class StoreConfig(BaseModel):
    path: str = "~/.nano-cache"
    max_entries: int = 10_000
    ttl_seconds: int = 0                  # 0 = never expire


class CacheConfig(BaseModel):
    similarity_threshold: float = 0.92   # 0.0-1.0, higher = stricter match
    enabled: bool = True
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    # nano-proxy middleware mode
    proxy_middleware: bool = False
    proxy_port: int = 8766               # cache layer port (sits in front of nano-proxy)


def load_config(path: str | Path | None = None) -> CacheConfig:
    if path and Path(path).exists():
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return CacheConfig.model_validate(raw or {})
    return CacheConfig()
