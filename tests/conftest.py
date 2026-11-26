import json
from collections.abc import Callable
from typing import Any

import pytest

from agent.config import Settings
from agent.core import Agent
from agent.llm import Reply, ToolCall
from agent.usage import Usage


class ScriptedModel:
    """Модель по сценарию: каждый вызов отдаёт следующий ответ и запоминает запрос."""

    def __init__(self, replies: list[Reply]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        timeout: float,
        max_tokens: int,
        json_out: bool = False,
    ) -> Reply:
        self.calls.append(
            {"model": model, "messages": list(messages), "tools": tools, "json_out": json_out}
        )
        if not self.replies:
            raise AssertionError("модель вызвана больше раз, чем в сценарии")
        return self.replies.pop(0)


def answer(raw: dict[str, Any], tokens: int = 100) -> Reply:
    return Reply(content=json.dumps(raw, ensure_ascii=False), tokens_in=tokens, out=20, model="m")


def calls(*items: tuple[str, dict[str, Any]]) -> Reply:
    return Reply(
        content="",
        tool_calls=[
            ToolCall(f"c{i}", name, json.dumps(args)) for i, (name, args) in enumerate(items)
        ],
        tokens_in=50,
        out=10,
        model="m",
    )


def text(t: str) -> dict[str, Any]:
    return {"messages": [{"kind": "answer", "text": t}]}


@pytest.fixture
def make_agent() -> Callable[..., tuple[Agent, ScriptedModel]]:
    def make(replies: list[Reply], **over: Any) -> tuple[Agent, ScriptedModel]:
        model = ScriptedModel(replies)
        settings = Settings(fake=False, model_strong="s", model_cheap="c", **over)
        return Agent(settings, Usage(":memory:"), model), model

    return make


@pytest.fixture(scope="session", autouse=True)
def fixture_catalog(tmp_path_factory: pytest.TempPathFactory) -> None:
    import os
    from pathlib import Path

    from agent import tools
    from agent.build_index import build

    db = tmp_path_factory.mktemp("catalog") / "catalog.sqlite3"
    build(Path(__file__).parent / "fixtures" / "feed.xml", db)
    os.environ["CATALOG_DB"] = str(db)
    tools.catalog.cache_clear()
