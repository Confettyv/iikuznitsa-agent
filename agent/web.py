import json
import logging
import os
import re
import threading
from collections import OrderedDict
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agent import config, fast, skills
from agent.catalog import Offer
from agent.core import Agent, Request
from agent.llm import OpenAICompatible
from agent.tools import catalog
from agent.usage import Usage

STATIC = Path(__file__).resolve().parent.parent / "static"
VAT = 22
CARD_PARAMS = 4
HISTORY_TURNS = 6
SESSIONS_MAX = 2000
TEXT_MAX = 1000
PAGE = re.compile(r"store\.softline\.ru/[\w/.-]{0,120}")
PRICE_IN = float(os.environ.get("PRICE_IN_RUB_1M", "0"))
PRICE_OUT = float(os.environ.get("PRICE_OUT_RUB_1M", "0"))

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


def cost(usage: dict[str, Any]) -> float:
    return round((int(usage["in"]) * PRICE_IN + int(usage["out"]) * PRICE_OUT) / 1e6, 4)


def reply(
    agent: Agent, state: dict[str, Any], sid: str, text: str, page: str = ""
) -> dict[str, Any]:
    history = "\n".join(state["history"][-HISTORY_TURNS:])
    data = {"page": page} if PAGE.fullmatch(page) else {}
    req = Request("message", text, 0, f"chat:{sid}", data, state["memory"], history)
    res = fast.answer(text) or agent.handle(req)
    if res["memory"]:
        state["memory"] = res["memory"]
    said = " ".join(m["text"] for m in res["messages"])
    state["history"] += [f"клиент: {text}", f"помощник: {said}"]
    offers = [o for oid in res.get("offers", []) if (o := catalog().offer(oid))]
    q = res.get("quote")
    kp = quote(q["offer"], q["qty"]) if q else None
    return {
        "messages": res["messages"],
        "offers": [card(o) for o in offers],
        "quick_replies": res.get("quick_replies", []),
        "quote": kp,
        "task": track(state["task"], res, offers, kp),
        "steps": res.get("steps", []),
        "usage": {**res["usage"], "rub": cost(res["usage"])},
        "error": res["error"],
    }


class Handler(BaseHTTPRequestHandler):
    agent: Agent
    sessions: Sessions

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
        if self.path == "/health":
            self.send_json(200, {"ok": True})
        elif self.path in ("/", "/index.html"):
            self.send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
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
                self.send_json(200, reply(self.agent, state, sid, text, page))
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
    catalog()
    port = int(os.environ.get("PORT", "8080"))
    log.info("listening on %d, fake=%s", port, settings.fake)
    ThreadingHTTPServer((os.environ.get("HOST", "127.0.0.1"), port), Handler).serve_forever()


if __name__ == "__main__":
    main()
