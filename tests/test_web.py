from typing import Any

from agent.config import Settings
from agent.core import Agent
from agent.llm import LLMError, Reply
from agent.usage import Usage
from agent.web import Sessions, reply


class Down:
    def chat(self, *args: Any, **kwargs: Any) -> Reply:
        raise LLMError("connection refused")


def test_model_down_is_shown_as_failure_not_as_answer() -> None:
    agent = Agent(
        Settings(fake=False, model_strong="s", model_cheap="c"), Usage(":memory:"), Down()
    )
    out = reply(agent, Sessions().get("x"), "x", "нужна защита почты и файлов на 50 сотрудников")
    assert out["error"] and out["messages"] == [] and out["offers"] == []


def test_code_answer_needs_no_model_and_marks_the_task() -> None:
    agent = Agent(
        Settings(fake=False, model_strong="s", model_cheap="c"), Usage(":memory:"), Down()
    )
    state = Sessions().get("y")
    out = reply(agent, state, "y", "Сколько стоит Mailer?")
    assert out["error"] is None and out["usage"]["model"] == "код"
    assert out["task"]["variants"] == 1 and out["task"]["questions"] == 0
    assert state["history"][-2:][0] == "клиент: Сколько стоит Mailer?"
