from typing import Any

from agent.config import Settings
from agent.core import Agent
from agent.llm import LLMError, Reply
from agent.tools import catalog
from agent.usage import Usage
from agent.web import Sessions, quote, reply, track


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


def test_quote_vat_follows_registry() -> None:
    foreign, registered = quote(10, 10), quote(20, 1)
    assert foreign and foreign["vat_rate"] == 22 and foreign["vat"] == round(1000 * 22 / 122, 2)
    assert registered and registered["vat_rate"] == 0 and registered["vat"] is None


def test_task_counts_each_question_and_analog_only_when_looked_up() -> None:
    task = Sessions().get("z")["task"]
    asked = {"messages": [{"text": "Windows или Linux? Какой бюджет?"}], "steps": []}
    assert track(task, asked, [], None)["questions"] == 2
    domestic = [o for o in [catalog().offer(20)] if o]
    step = {"tool": "search_products", "args": {}}
    shown = {"messages": [{"text": "Вот варианты."}], "steps": [step]}
    assert track(task, shown, domestic, None)["analog"] is False
    looked = {"messages": [], "steps": [{"tool": "russian_analogs", "args": {}}]}
    assert track(task, looked, domestic, None)["analog"] is True
