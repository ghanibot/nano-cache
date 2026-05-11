from __future__ import annotations
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich import box

app = typer.Typer(name="nano-cache", add_completion=False)
console = Console(force_terminal=True)


@app.command()
def start(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    upstream: str = typer.Option("http://127.0.0.1:8765", "--upstream", "-u", help="nano-proxy or provider URL"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8766, "--port", "-p"),
):
    """Start nano-cache middleware in front of nano-proxy."""
    import uvicorn
    from nano_cache.config import load_config
    from nano_cache.middleware import create_middleware_app

    cfg = load_config(config)
    cfg.proxy_middleware = True

    console.print(f"\n[bold]nano-cache[/bold] v0.1.0")
    console.print(f"Listening on [cyan]http://{host}:{port}[/cyan]")
    console.print(f"Upstream: [yellow]{upstream}[/yellow]")
    console.print(f"Threshold: [green]{cfg.similarity_threshold}[/green]  Embedder: {cfg.embedder.provider}/{cfg.embedder.model}")

    fast_app = create_middleware_app(cfg, upstream)
    uvicorn.run(fast_app, host=host, port=port, log_level="warning")


@app.command()
def stats(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    url: str = typer.Option("http://127.0.0.1:8766", "--url"),
):
    """Show cache statistics."""
    import httpx
    try:
        data = httpx.get(f"{url}/stats", timeout=5).json()
    except Exception:
        # fallback: read from local store directly
        from nano_cache.config import load_config
        from nano_cache.store import CacheStore
        cfg = load_config(config)
        store = CacheStore(cfg.store.path, cfg.store.max_entries, cfg.store.ttl_seconds)
        data = store.stats()

    console.print(f"\nCache entries: [bold]{data['total_entries']}[/bold]")
    console.print(f"Total hits:    [bold green]{data['total_hits']}[/bold green]")

    if data.get("by_model"):
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
        table.add_column("Model")
        table.add_column("Entries", justify="right")
        table.add_column("Hits", justify="right")
        for row in data["by_model"]:
            table.add_row(row["model"], str(row["entries"]), str(row["hits"]))
        console.print(table)


@app.command()
def clear(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    model: str = typer.Option("", "--model", "-m", help="Clear only this model's cache"),
):
    """Clear cache entries."""
    from nano_cache.config import load_config
    from nano_cache.store import CacheStore
    cfg = load_config(config)
    store = CacheStore(cfg.store.path, cfg.store.max_entries, cfg.store.ttl_seconds)
    n = store.clear(model=model)
    label = f"model={model}" if model else "all"
    console.print(f"Cleared [bold]{n}[/bold] entries ({label})")


@app.command()
def export(
    output: Path = typer.Argument(..., help="Output JSON file"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
):
    """Export cache to JSON."""
    from nano_cache.config import load_config
    from nano_cache.store import CacheStore
    cfg = load_config(config)
    store = CacheStore(cfg.store.path, cfg.store.max_entries, cfg.store.ttl_seconds)
    n = store.export(str(output))
    console.print(f"Exported [bold]{n}[/bold] entries to [dim]{output}[/dim]")
