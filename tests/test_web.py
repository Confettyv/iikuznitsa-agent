import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from agent.config import Settings
from agent.core import Agent
from agent.llm import LLMError, Reply
from agent.manager_support import ManagerInbox
from agent.tools import catalog
from agent.usage import Usage
from agent.web import Handler, Sessions, quote, reply, track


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


class SendsToManager:
    def chat(self, *args: Any, **kwargs: Any) -> Reply:
        text = "Условия закупки проверит менеджер: передайте заявку кнопкой «Передать менеджеру»."
        body = {"messages": [{"kind": "answer", "text": text}]}
        return Reply(json.dumps(body, ensure_ascii=False))


def test_answer_sending_to_manager_gets_manager_button() -> None:
    agent = Agent(
        Settings(fake=False, model_strong="s", model_cheap="c"),
        Usage(":memory:"),
        SendsToManager(),
    )
    out = reply(agent, Sessions().get("g"), "g", "Мы бюджетная организация, как купить выгоднее?")
    assert [m["kind"] for m in out["messages"]] == ["handoff"]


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


def test_chat_reaches_manager_and_back_over_http(tmp_path: Path) -> None:
    settings = Settings(fake=False, manager_dashboard_key="k" * 16)
    Handler.agent = Agent(settings, Usage(":memory:"), Down())
    Handler.sessions = Sessions()
    Handler.manager_inbox = ManagerInbox(tmp_path / "req.json")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(path: str, body: dict[str, Any], key: str = "") -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        req = Request(base + path, json.dumps(body).encode(), headers)
        with urlopen(req, timeout=5) as r:
            out: dict[str, Any] = json.load(r)
            return out

    try:
        assert post("/api/chat", {"sid": "s", "text": "Сколько стоит Mailer?"})["error"] is None
        ticket = post("/api/manager/request", {"sid": "s", "name": "Иван", "email": "a@b.ru"})
        post("/api/chat", {"sid": "s", "text": "Можно оплатить заказ частями?"})
        answer = {"ticket_id": ticket["id"], "text": "Счёт готов", "save": True}
        post("/api/manager/respond", answer, "k" * 16)
        with urlopen(f"{base}/api/chat/events?sid=s&after=0", timeout=5) as r:
            assert [m["text"] for m in json.load(r)["messages"]] == ["Счёт готов"]
        assert post("/api/chat", {"sid": "s", "text": "Спасибо"})["human"] is True
        post("/api/manager/close", {"ticket_id": ticket["id"]}, "k" * 16)
        with urlopen(f"{base}/api/chat/events?sid=s&after=1", timeout=5) as r:
            assert json.load(r)["status"] == "closed"
        again = post("/api/chat", {"sid": "n", "text": "А можно оплатить заказ частями"})
        assert again["messages"][0]["text"].startswith("Счёт готов")
    finally:
        server.shutdown()
