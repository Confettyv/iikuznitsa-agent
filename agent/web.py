import hmac
import json
import logging
import re
import threading
from collections import OrderedDict
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from agent import config, fast, skills
from agent.catalog import Offer
from agent.core import Agent, Request
from agent.llm import OpenAICompatible
from agent.manager_support import ManagerInbox
from agent.tools import catalog
from agent.usage import Usage

STATIC = Path(__file__).resolve().parent.parent / "static"
VAT = 22
CARD_PARAMS = 4
HISTORY_TURNS = 6
SESSIONS_MAX = 2000
TEXT_MAX = 1000
PAGE = re.compile(r"store\.softline\.ru/[\w/.-]{0,120}")
TO_MANAGER = re.compile(r"передать менеджеру|передайте .{0,30}менеджер", re.I)
log = logging.getLogger("web")


class Sessions:
    def __init__(self) -> None:
        self.items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, sid: str) -> dict[str, Any]:
        with self.lock:
            state = self.items.pop(sid, None) or {
                "memory": "",
                "history": [],
                "task": {
                    "questions": 0,
                    "variants": 0,
                    "budget": False,
                    "analog": False,
                    "quote": False,
                },
                "lock": threading.Lock(),
            }
            self.items[sid] = state
            while len(self.items) > SESSIONS_MAX:
                self.items.popitem(last=False)
            return state

    def delete(self, sid: str) -> None:
        with self.lock:
            self.items.pop(sid, None)


def card(offer: Offer) -> dict[str, Any]:
    out = offer.card()
    out["params"] = {
        k: v for k, v in offer.params.items() if len(v) <= 40 and "реестр" not in k.lower()
    }
    out["params"] = dict(list(out["params"].items())[:CARD_PARAMS])
    return out


def quote(offer_id: int, need: int) -> dict[str, Any] | None:
    offer = catalog().offer(offer_id)
    if offer is None or not offer.priced:
        return None
    qty = offer.packs(need)
    total = round(offer.price * qty, 2)
    rate = 0 if offer.registry else None if offer.domestic else VAT
    vat = round(total * rate / (100 + rate), 2) if rate else None
    notes = {
        0: "без НДС: ПО из реестра, пп. 26 п. 2 ст. 149 НК РФ",
        None: "НДС 22% или без НДС, если ПО в реестре: уточнит менеджер",
    }
    return {
        "sku": offer.id,
        "name": offer.name,
        "qty": qty,
        "need": need,
        "price": offer.price,
        "total": total,
        "vat": vat,
        "vat_rate": rate,
        "vat_note": notes.get(rate, f"в т. ч. НДС {VAT}%"),
        "payment": "предоплата",
        "delivery": "электронная поставка, срок указан на карточке товара",
        "valid_until": (date.today() + timedelta(days=14)).strftime("%d.%m.%Y"),
    }


def track(
    task: dict[str, Any], res: dict[str, Any], offers: list[Offer], kp: Any
) -> dict[str, Any]:
    asked = sum(m["text"].count("?") for m in res["messages"])
    task["questions"] += asked if not offers and not task["variants"] else 0
    task["variants"] = max(task["variants"], len(offers))
    task["budget"] |= any("budget" in s["args"] for s in res.get("steps", []))
    looked = any(s["tool"] == "russian_analogs" for s in res.get("steps", []))
    task["analog"] |= looked and any(o.domestic for o in offers)
    task["quote"] |= kp is not None
    return task


def cost(usage: dict[str, Any], settings: config.Settings) -> float:
    return round(
        (
            int(usage["in"]) * settings.price_in_rub_1m
            + int(usage["out"]) * settings.price_out_rub_1m
        )
        / 1e6,
        4,
    )


def reply(
    agent: Agent, state: dict[str, Any], sid: str, text: str, page: str = "", language: str = "ru",
    selection: dict[str, Any] | None = None, saved: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    history = "\n".join(state["history"][-HISTORY_TURNS:])
    data: dict[str, Any] = {"language": language}
    if PAGE.fullmatch(page):
        data["page"] = page
    if selection:
        try:
            selected = catalog().offer(int(selection.get("id", 0)))
        except (TypeError, ValueError):
            selected = None
        if selected:
            data["selected_offer"] = card(selected)
    req = Request("message", text, 0, f"chat:{sid}", data, state["memory"], history)
    res = fast.answer(text, saved) or agent.handle(req)
    if res["memory"]:
        state["memory"] = res["memory"]
    said = " ".join(m["text"] for m in res["messages"])
    state["history"] += [f"клиент: {text}", f"помощник: {said}"]
    offers = [o for oid in res.get("offers", []) if (o := catalog().offer(oid))]
    q = res.get("quote")
    kp = quote(q["offer"], q["qty"]) if q else None
    messages = [
        {**m, "kind": "handoff"} if TO_MANAGER.search(m["text"]) else m for m in res["messages"]
    ]
    return {
        "messages": messages,
        "offers": [card(o) for o in offers],
        "quick_replies": res.get("quick_replies", []),
        "quote": kp,
        "task": track(state["task"], res, offers, kp),
        "selected_offer": data.get("selected_offer"),
        "steps": res.get("steps", []),
        "usage": {**res["usage"], "rub": cost(res["usage"], agent.settings)},
        "error": res["error"],
    }


class Handler(BaseHTTPRequestHandler):
    agent: Agent
    sessions: Sessions
    manager_inbox: ManagerInbox

    def manager_authorized(self) -> bool:
        expected = self.agent.settings.manager_dashboard_key
        supplied = self.headers.get("Authorization", "")
        return bool(expected) and hmac.compare_digest(supplied, "Bearer " + expected)

    def send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code: int, data: Any) -> None:
        self.send(code, json.dumps(data, ensure_ascii=False).encode(), "application/json")

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path == "/manager":
            page = (STATIC / "manager.html").read_bytes()
            return self.send(200, page, "text/html; charset=utf-8")
        if parsed.path == "/api/manager/requests":
            if not self.manager_authorized():
                return self.send_json(401, {"error": "manager key required"})
            return self.send_json(200, {"requests": self.manager_inbox.list()})
        if parsed.path == "/api/chat/events":
            query = parse_qs(parsed.query)
            sid = str((query.get("sid") or [""])[0])[:64]
            try:
                after = max(0, int((query.get("after") or ["0"])[0]))
            except ValueError:
                after = 0
            last_id = self.sessions.get(sid).get("ticket_id") or ""
            ticket = self.manager_inbox.by_sid(sid) or self.manager_inbox.by_id(last_id)
            messages = ticket.get("messages", []) if ticket else []
            replies = [m for m in messages if m.get("role") == "manager"]
            status = ticket.get("status", "") if ticket else ""
            return self.send_json(
                200,
                {
                    "messages": replies[after:],
                    "cursor": len(replies),
                    "status": status,
                    "manager_online": status == "active",
                },
            )
        if self.path == "/health":
            self.send_json(200, {"ok": True})
        elif self.path in ("/", "/index.html"):
            self.send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path == "/api/manager/proposal":
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if size > 100_000:
                    return self.send_json(413, {"error": "request too large"})
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("request body must be an object")
                sid = str(body.get("sid", ""))[:64]
                if not sid:
                    raise ValueError("sid is required")
                existing = self.manager_inbox.by_sid(sid)
                if existing:
                    self.manager_inbox.update_context(
                        existing["id"], body.get("selected_offer"), body.get("proposal")
                    )
                    created = self.manager_inbox.by_id(existing["id"]) or existing
                else:
                    body["sid"] = sid
                    body["name"] = body.get("name") or "Посетитель сайта"
                    body["summary"] = body.get("summary") or "В чате собран черновик КП."
                    body["auto_proposal"] = True
                    created = self.manager_inbox.create(body)
                state = self.sessions.get(sid)
                with state["lock"]:
                    state["ticket_id"] = created["id"]
                return self.send_json(201, {"id": created["id"], "cursor": 0})
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                return self.send_json(400, {"error": str(e)[:200]})
        if self.path == "/api/manager/request":
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if size > 100_000:
                    return self.send_json(413, {"error": "request too large"})
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("request body must be an object")
                created = self.manager_inbox.create(body)
                state = self.sessions.get(created["sid"])
                with state["lock"]:
                    state["ticket_id"] = created["id"]
                replies = sum(1 for m in created["messages"] if m["role"] == "manager")
                return self.send_json(201, {"id": created["id"], "cursor": replies})
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                return self.send_json(400, {"error": str(e)[:200]})
        if self.path == "/api/manager/respond":
            if not self.manager_authorized():
                return self.send_json(401, {"error": "manager key required"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(size, 8_192)))
                if not isinstance(body, dict):
                    raise ValueError("request body must be an object")
                ticket_id, text = str(body["ticket_id"])[:64], str(body["text"]).strip()[:2000]
                if not text:
                    raise ValueError("message is empty")
                ticket = self.manager_inbox.add_message(ticket_id, "manager", text)
                if ticket is None:
                    return self.send_json(404, {"error": "request not found"})
                if body.get("save") is True:
                    self.manager_inbox.save_answer(ticket, text)
                state = self.sessions.get(ticket["sid"])
                with state["lock"]:
                    state["ticket_id"] = ticket_id
                    state["human"] = True
                return self.send_json(200, {"ok": True})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self.send_json(400, {"error": str(e)[:200]})
        if self.path == "/api/manager/close":
            if not self.manager_authorized():
                return self.send_json(401, {"error": "manager key required"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(size, 1_024)))
                ticket = self.manager_inbox.set_status(str(body["ticket_id"])[:64], "closed")
                if ticket is None:
                    return self.send_json(404, {"error": "request not found"})
                state = self.sessions.get(ticket["sid"])
                with state["lock"]:
                    state["human"] = False
                return self.send_json(200, {"ok": True})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self.send_json(400, {"error": str(e)[:200]})
        if self.path == "/api/manager/join":
            if not self.manager_authorized():
                return self.send_json(401, {"error": "manager key required"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(size, 1_024)))
                if not isinstance(body, dict):
                    raise ValueError("request body must be an object")
                ticket_id = str(body["ticket_id"])[:64]
                ticket = self.manager_inbox.set_status(ticket_id, "active")
                if ticket is None:
                    return self.send_json(404, {"error": "request not found"})
                state = self.sessions.get(ticket["sid"])
                with state["lock"]:
                    state["ticket_id"] = ticket_id
                    state["human"] = True
                return self.send_json(200, {"ok": True})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self.send_json(400, {"error": str(e)[:200]})
        if self.path == "/api/chat/delete":
            try:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(size, 1024)))
                sid = str(body["sid"])[:64]
            except (ValueError, KeyError, TypeError):
                return self.send_json(400, {"error": "нужен sid"})
            self.sessions.delete(sid)
            return self.send_json(200, {"ok": True})
        if self.path != "/api/chat":
            return self.send_json(404, {"error": "not found"})
        try:
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(size, 16_384)))
            sid, text = str(body["sid"])[:64], str(body["text"]).strip()[:TEXT_MAX]
        except (ValueError, KeyError, TypeError):
            return self.send_json(400, {"error": "нужны sid и text"})
        if not text:
            return self.send_json(400, {"error": "пустое сообщение"})
        state = self.sessions.get(sid)
        with state["lock"]:
            try:
                page = str(body.get("page", ""))
                language = "en" if body.get("language") == "en" else "ru"
                ticket = self.manager_inbox.by_sid(sid)
                if ticket:
                    state["ticket_id"] = ticket["id"]
                    if ticket.get("status") == "active":
                        state["human"] = True
                open_id = ticket["id"] if ticket else None
                if open_id:
                    self.manager_inbox.add_message(open_id, "customer", text)
                if state.get("human") and open_id:
                    return self.send_json(200, {"human": True, "messages": []})
                result = reply(
                    self.agent, state, sid, text, page, language, body.get("selection"),
                    self.manager_inbox.answers(),
                )
                if open_id:
                    for message in result.get("messages", []):
                        self.manager_inbox.add_message(open_id, "assistant", message["text"])
                    selected = result.get("selected_offer")
                    self.manager_inbox.update_context(open_id, selected, result.get("quote"))
                self.send_json(200, result)
            except Exception:
                log.exception("chat failed")
                self.send_json(500, {"error": "не получилось ответить"})

    def log_message(self, format: str, *args: Any) -> None:
        log.info("%s %s", self.address_string(), format % args)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if bad := skills.problems():
        raise SystemExit("навыки: " + "; ".join(bad))
    settings = config.load()
    model = OpenAICompatible(settings.llm_url, settings.llm_key) if settings.llm_url else None
    Handler.agent = Agent(settings, Usage(settings.usage_db), model)
    Handler.sessions = Sessions()
    requests_path = Path(settings.manager_requests_db)
    if not requests_path.is_absolute():
        requests_path = config.ROOT / requests_path
    Handler.manager_inbox = ManagerInbox(requests_path)
    catalog()
    log.info("listening on %d, fake=%s", settings.port, settings.fake)
    ThreadingHTTPServer((settings.host, settings.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
