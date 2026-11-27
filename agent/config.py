"""Настройки из .env и окружения; окружение главнее. Образец — .env.example."""

import os
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


@dataclass(frozen=True)
class Settings:
    fake: bool = True
    llm_url: str = ""
    llm_key: str = ""
    model_strong: str = ""
    model_cheap: str = ""
    sim_model: str = ""
    host: str = "127.0.0.1"
    port: int = 8080
    catalog_db: str = "data/catalog.sqlite3"
    price_in_rub_1m: float = 0.0
    price_out_rub_1m: float = 0.0
    usage_db: str = "data/usage.sqlite3"
    token_cap: int = 50_000  # на один ключ бюджета (заказ, чат, пользователь)
    context_token_cap: int = 12_000
    tool_output_cap: int = 8_000
    call_timeout: float = 60.0
    event_timeout: float = 120.0
    manager_dashboard_key: str = ""
    manager_requests_db: str = "data/manager_requests.json"


def load(env_file: Path | None = None) -> Settings:
    """Load every setting from .env, then let the process environment override it."""
    raw = _read_env(env_file or ROOT / ".env")
    raw.update(os.environ)
    values: dict[str, object] = {}
    defaults = Settings()
    for f in fields(Settings):
        name = "AGENT_FAKE" if f.name == "fake" else f.name.upper()
        if name not in raw:
            continue
        text, kind = raw[name], type(getattr(defaults, f.name))
        values[f.name] = text not in ("0", "false", "no", "") if kind is bool else kind(text)
    return Settings(**values)  # type: ignore[arg-type]
