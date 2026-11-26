"""Расход токенов по ключу бюджета (заказ, чат, пользователь) — чтобы один разговор
не съел весь баланс. SQLite, один файл; ":memory:" для тестов."""

import sqlite3
import threading
import time
from pathlib import Path


class Usage:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS usage (ts REAL, key TEXT, skill TEXT, model TEXT,"
                " tokens_in INTEGER, cached INTEGER, out INTEGER)"
            )
            self.db.execute("CREATE INDEX IF NOT EXISTS usage_key ON usage (key)")

    def add(self, key: str, skill: str, model: str, tokens_in: int, cached: int, out: int) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?, ?)",
                (time.time(), key, skill, model, tokens_in, cached, out),
            )

    def spent(self, key: str) -> int:
        with self.lock:
            row = self.db.execute(
                "SELECT COALESCE(SUM(tokens_in + out), 0) FROM usage WHERE key = ?", (key,)
            ).fetchone()
        return int(row[0])
