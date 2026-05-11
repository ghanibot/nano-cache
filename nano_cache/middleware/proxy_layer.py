"""
nano-cache middleware — sits in front of nano-proxy.

Request flow:
  Client → nano-cache (port 8766) → [cache hit? return] → nano-proxy (port 8765) → LLM provider
"""
from __future__ import annotations
import json
import hashlib
import time
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from nano_cache.cache import Cache
from nano_cache.config import CacheConfig


def create_middleware_app(cfg: CacheConfig, upstream_url: str) -> FastAPI:
    app = FastAPI(title="nano-cache-middleware", version="0.1.0")
    cache = Cache(config=cfg)
    http = httpx.AsyncClient(timeout=120.0)

    app.state.cache = cache

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "cache": "enabled" if cfg.enabled else "disabled"}

    @app.get("/stats")
    async def stats() -> dict:
        return cache.stats()

    @app.api_route("/{path:path}", methods=["POST", "GET"])
    async def proxy(path: str, request: Request) -> Response:
        if request.method != "POST":
            resp = await http.request(request.method, f"{upstream_url}/{path}", headers=dict(request.headers))
            return Response(content=resp.content, status_code=resp.status_code, headers=dict(resp.headers))

        body = await request.body()
        query, model = _extract_query_model(body)

        if query and cfg.enabled:
            result = cache.get(query, model=model)
            if result.hit:
                hit_resp = _build_cached_response(result.response, model)
                return JSONResponse(hit_resp, headers={"X-Cache": "HIT", "X-Cache-Similarity": f"{result.similarity:.3f}"})

        # Cache miss — forward to upstream (nano-proxy or direct provider)
        upstream_resp = await http.post(
            f"{upstream_url}/{path}",
            headers={k: v for k, v in request.headers.items() if k.lower() != "host"},
            content=body,
            timeout=120.0,
        )

        if upstream_resp.status_code == 200 and query:
            response_text = _extract_response_text(upstream_resp.content)
            if response_text:
                cache.set(query, response_text, model=model)

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers={k: v for k, v in upstream_resp.headers.items() if k.lower() != "transfer-encoding"},
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    return app


def _extract_query_model(body: bytes) -> tuple[str, str]:
    try:
        data = json.loads(body)
        model = data.get("model", "")
        # OpenAI format
        messages = data.get("messages", [])
        if messages:
            last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
            return str(last_user), model
        # Anthropic format
        if "messages" in data:
            last = data["messages"][-1].get("content", "")
            if isinstance(last, list):
                last = " ".join(b.get("text", "") for b in last if isinstance(b, dict))
            return str(last), model
        prompt = data.get("prompt", "")
        return str(prompt), model
    except Exception:
        return "", ""


def _extract_response_text(body: bytes) -> str:
    try:
        data = json.loads(body)
        # OpenAI format
        choices = data.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "") or choices[0].get("text", "")
        # Anthropic format
        content = data.get("content", [])
        if content and isinstance(content, list):
            return content[0].get("text", "")
    except Exception:
        pass
    return ""


def _build_cached_response(text: str, model: str) -> dict:
    return {
        "id": "cache-hit",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "cached": True,
    }
