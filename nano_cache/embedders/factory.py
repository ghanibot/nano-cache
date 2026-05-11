from nano_cache.config import EmbedderConfig
from nano_cache.embedders.base import BaseEmbedder


def get_embedder(cfg: EmbedderConfig) -> BaseEmbedder:
    if cfg.provider == "local":
        from nano_cache.embedders.local import LocalEmbedder
        return LocalEmbedder(cfg.model)

    if cfg.provider == "openai":
        from nano_cache.embedders.openai_emb import OpenAIEmbedder
        return OpenAIEmbedder(model=cfg.model, api_key_env=cfg.api_key_env)

    if cfg.provider == "proxy":
        # Route embedding calls through nano-proxy
        from nano_cache.embedders.openai_emb import OpenAIEmbedder
        return OpenAIEmbedder(
            model=cfg.model,
            api_key_env=cfg.api_key_env,
            base_url=f"{cfg.proxy_url.rstrip('/')}/openai/v1",
        )

    raise ValueError(f"Unknown embedder provider: {cfg.provider!r}. Use: local | openai | proxy")
