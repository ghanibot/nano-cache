<div align="center">

<img src="banner/nano-cache-banner.png" alt="nano-cache" width="800"/>

<br/>

**Semantic LLM response cache — similar queries return cached results, skip the API call entirely.**

[![Python](https://img.shields.io/badge/python-3.10+-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.1.0-6366f1.svg)]()
[![Windows](https://img.shields.io/badge/windows-first-0078D4.svg?logo=windows&logoColor=white)]()
[![Storage](https://img.shields.io/badge/store-sqlite%20%2B%20numpy-ff6b35.svg)]()

</div>

---

## The Problem

Every LLM call costs money and time. AI agents running hundreds of evaluations, pipelines re-running the same prompts, developers testing the same queries — all of them pay the API cost again and again for **identical or near-identical questions**.

Existing caches only match **exact strings**. Ask the same thing in different words and you pay twice.

**nano-cache fixes this with semantic matching — if the meaning is the same, return the cached result.**

---

## The Solution

nano-cache embeds every query as a vector. On each new request, it searches cached vectors using cosine similarity. If similarity exceeds the threshold (default 0.92), the cached response is returned instantly — no API call, no latency, no cost.

```
Query 1: "What is the capital of Indonesia?"   → API call → cached ✓
Query 2: "Indonesia's capital city?"           → 96% similar → CACHE HIT ✓
Query 3: "Capital of Indonesia"                → 94% similar → CACHE HIT ✓
Query 4: "What is the largest city in Java?"   → 41% similar → API call (different meaning)
```

---

## What Makes It Different

| Problem with existing tools | nano-cache solution |
|---|---|
| Exact-match only — same meaning, different words = cache miss | **Semantic matching** — cosine similarity on embeddings, configurable threshold |
| Requires Redis / external server | **Zero external services** — SQLite + numpy, runs anywhere |
| Cloud-only caching (privacy risk) | **Fully local** — data never leaves your machine |
| No integration with LLM proxies | **nano-proxy middleware** — transparent layer, no code changes needed |
| Hard to use — complex setup | **2-door API** — direct Python or automatic middleware mode |
| Windows support broken | **Windows-first** — tested on PowerShell, no POSIX assumptions |
| No cost visibility | **Hit statistics** — per-model hit counts, total savings visible |

---

## Quick Start

```bash
# Install (local embeddings — free, offline)
pip install "git+https://github.com/ghanibot/nano-cache.git#egg=nano-cache[local]"

# Install with OpenAI embeddings
pip install "git+https://github.com/ghanibot/nano-cache.git#egg=nano-cache[openai]"

# Check cache stats
nano-cache stats

# Clear cache
nano-cache clear

# Export cache to JSON
nano-cache export cache_backup.json
```

---

## Door 1 — Direct Python API

Use nano-cache directly in any Python code. Full control, zero dependencies on running servers.

```python
from nano_cache import Cache

cache = Cache()  # local embeddings, default config

# Manual get/set
result = cache.get("What is Python?", model="claude-haiku-4-5-20251001")
if result.hit:
    print(f"Cache hit! ({result.similarity:.2f}) {result.response}")
else:
    response = my_llm_call("What is Python?")
    cache.set("What is Python?", response, model="claude-haiku-4-5-20251001")

# Or wrap any LLM function — one line
response, hit = cache.wrap(
    my_llm_call,
    "What is Python?",
    model="claude-haiku-4-5-20251001",
    provider="anthropic",
)
print(f"{'CACHED' if hit else 'API'}: {response}")
```

### Integration with nano-eval

```python
from nano_cache import Cache
from nano_eval.runners.anthropic import AnthropicRunner
from nano_eval.config.schema import ModelConfig

cache = Cache()
runner = AnthropicRunner(ModelConfig())

def cached_run(prompt: str) -> str:
    response, hit = cache.wrap(
        lambda q: runner.run(q)[0],
        prompt,
        model="claude-haiku-4-5-20251001",
    )
    return response

# Run 500 eval cases — repeated queries hit cache, skip API
```

---

## Door 2 — Middleware (sits in front of nano-proxy)

Start nano-cache as a transparent HTTP layer. **Zero code changes** — just point your client at a different port.

```bash
# Start nano-proxy first (port 8765)
nano-proxy start

# Start nano-cache middleware in front (port 8766)
nano-cache start --upstream http://localhost:8765
```

```
Client → http://localhost:8766  (nano-cache)
              ↓ cache miss only
         http://localhost:8765  (nano-proxy)
              ↓
         Anthropic / Groq / Gemini / Ollama / ...
```

```python
import anthropic

# Before: direct to nano-proxy
client = anthropic.Anthropic(base_url="http://localhost:8765/anthropic")

# After: through nano-cache (add cache with 1 port change)
client = anthropic.Anthropic(base_url="http://localhost:8766/anthropic")
```

Cache hits return instantly with headers:
```
X-Cache: HIT
X-Cache-Similarity: 0.971
```

---

## Configuration

```yaml
# configs/cache.yaml
similarity_threshold: 0.92   # 0.0–1.0 — higher = stricter match, lower = more hits
enabled: true

embedder:
  provider: local              # local (free) | openai | proxy (via nano-proxy)
  model: "all-MiniLM-L6-v2"  # local model; "text-embedding-3-small" for openai

store:
  path: "~/.nano-cache"        # SQLite lives here
  max_entries: 10000           # evict oldest when exceeded
  ttl_seconds: 0               # 0 = never expire; 86400 = 24h TTL

# Middleware mode
proxy_middleware: false
proxy_port: 8766
```

```python
from nano_cache import Cache, load_config

cfg = load_config("configs/cache.yaml")
cache = Cache(config=cfg)
```

---

## Threshold Guide

| Threshold | Behavior | Best for |
|---|---|---|
| `0.99` | Near-exact match only | When responses must be precise |
| `0.92` | Same meaning, different words **(default)** | General use |
| `0.85` | Same topic, loosely related | High cache-hit rate, looser matching |
| `0.75` | Broad topic match | Maximum savings, lowest accuracy |

---

## Embedder Providers

| Provider | Model | Cost | Requires |
|---|---|---|---|
| `local` | `all-MiniLM-L6-v2` | **Free, offline** | `pip install nano-cache[local]` |
| `openai` | `text-embedding-3-small` | $0.02 / 1M tokens | `OPENAI_API_KEY` + `pip install nano-cache[openai]` |
| `proxy` | any via nano-proxy | depends on provider | nano-proxy running |

---

## Architecture

```
nano_cache/
├── Cache              — Door 1: get() / set() / wrap()
│   └── CacheStore     — SQLite + numpy cosine similarity search
│       └── atomic_writer — temp + os.replace, zero corruption on crash
├── EmbedderFactory    — local (sentence-transformers) | openai | proxy
│   ├── LocalEmbedder      — SentenceTransformer, free, offline
│   └── OpenAIEmbedder     — text-embedding-3-small/large
└── Middleware         — Door 2: FastAPI transparent HTTP layer
    └── proxy_layer    — intercept POST, extract query, check cache, forward on miss
```

---

## CLI Reference

```bash
nano-cache start                                    # Start middleware (port 8766)
nano-cache start --upstream http://localhost:8765   # Point at nano-proxy
nano-cache start --config cache.yaml               # Custom config
nano-cache stats                                    # Cache hit stats per model
nano-cache clear                                    # Clear all entries
nano-cache clear --model claude-haiku-4-5-20251001 # Clear one model's cache
nano-cache export backup.json                       # Export all entries to JSON
```

---

## Real-World Savings

Running 500 eval cases with 40% similar queries:

| Without nano-cache | With nano-cache |
|---|---|
| 500 API calls | ~300 API calls |
| $0.050 (haiku) | ~$0.030 |
| ~125 seconds | ~75 seconds |

The more you re-run evals, the greater the savings — cache persists across runs.

---

## Integration with nano-* Ecosystem

```
nano-eval  ──┐
nano-memory ──┤→ nano-cache (port 8766) → nano-proxy (port 8765) → LLM providers
nano-orchestrator ──┘
```

Set one env var, all nano-* projects route through the cache layer automatically:

```bash
export NANO_PROXY_URL=http://localhost:8766  # point at cache instead of proxy
```

---

## Contributing

```bash
git clone https://github.com/ghanibot/nano-cache
cd nano-cache
pip install -e ".[dev,local]"
pytest
```

---

## License

MIT — see [LICENSE](LICENSE)
