from __future__ import annotations
import json
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
import numpy as np


class CacheStore:
    def __init__(self, path: str = "~/.nano-cache", max_entries: int = 10_000, ttl_seconds: int = 0) -> None:
        self._dir = Path(path).expanduser()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._dir / "cache.db"
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_hash TEXT NOT NULL,
                    query TEXT NOT NULL,
                    response TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    hits INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_hit_at REAL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_model ON cache(model)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_created ON cache(created_at)")

    def save(self, query: str, response: str, embedding: np.ndarray, model: str = "", provider: str = "") -> int:
        import hashlib
        qhash = hashlib.sha256(query.encode()).hexdigest()[:16]
        blob = embedding.astype(np.float32).tobytes()
        now = time.time()
        with self._lock:
            with self._conn() as conn:
                cur = conn.execute(
                    "INSERT INTO cache (query_hash, query, response, embedding, model, provider, created_at) VALUES (?,?,?,?,?,?,?)",
                    (qhash, query, response, blob, model, provider, now),
                )
                row_id = cur.lastrowid
                # Evict oldest if over limit
                count = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
                if count > self._max_entries:
                    conn.execute(
                        "DELETE FROM cache WHERE id IN (SELECT id FROM cache ORDER BY created_at ASC LIMIT ?)",
                        (count - self._max_entries,),
                    )
        return row_id

    def search(self, embedding: np.ndarray, model: str = "", top_k: int = 1) -> list[dict]:
        now = time.time()
        with self._lock:
            with self._conn() as conn:
                query = "SELECT id, query, response, embedding, model, provider, hits, created_at FROM cache"
                params: list = []
                if model:
                    query += " WHERE model = ?"
                    params.append(model)
                if self._ttl > 0:
                    clause = " AND" if params else " WHERE"
                    query += f"{clause} created_at > ?"
                    params.append(now - self._ttl)
                rows = conn.execute(query, params).fetchall()

        if not rows:
            return []

        query_vec = embedding.astype(np.float32)
        results = []
        for row in rows:
            stored = np.frombuffer(row["embedding"], dtype=np.float32)
            if stored.shape != query_vec.shape:
                continue
            similarity = float(np.dot(query_vec, stored))
            results.append({
                "id": row["id"],
                "query": row["query"],
                "response": row["response"],
                "model": row["model"],
                "provider": row["provider"],
                "hits": row["hits"],
                "similarity": similarity,
                "created_at": row["created_at"],
            })

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

    def record_hit(self, entry_id: int) -> None:
        with self._lock:
            with self._conn() as conn:
                conn.execute(
                    "UPDATE cache SET hits = hits + 1, last_hit_at = ? WHERE id = ?",
                    (time.time(), entry_id),
                )

    def stats(self) -> dict:
        with self._lock:
            with self._conn() as conn:
                total = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
                total_hits = conn.execute("SELECT SUM(hits) FROM cache").fetchone()[0] or 0
                by_model = conn.execute(
                    "SELECT model, COUNT(*) as cnt, SUM(hits) as h FROM cache GROUP BY model"
                ).fetchall()
        return {
            "total_entries": total,
            "total_hits": total_hits,
            "by_model": [{"model": r["model"], "entries": r["cnt"], "hits": r["h"] or 0} for r in by_model],
        }

    def clear(self, model: str = "") -> int:
        with self._lock:
            with self._conn() as conn:
                if model:
                    cur = conn.execute("DELETE FROM cache WHERE model = ?", (model,))
                else:
                    cur = conn.execute("DELETE FROM cache")
                return cur.rowcount

    def export(self, out_path: str) -> int:
        with self._lock:
            with self._conn() as conn:
                rows = conn.execute(
                    "SELECT id, query, response, model, provider, hits, created_at FROM cache"
                ).fetchall()
        data = [dict(r) for r in rows]
        Path(out_path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        return len(data)
