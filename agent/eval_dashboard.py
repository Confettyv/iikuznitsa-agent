"""Локальная панель для запуска проверок и ручного сравнения ответов."""

import json
import logging
import re
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from agent import config
from agent.core import Agent
from agent.llm import OpenAICompatible
from agent.scenarios import PUBLIC, check, real_sample
from agent.usage import Usage
from agent.web import Sessions, reply

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CHATS = DATA / "support-chats"
RESULTS = DATA / "eval-dashboard-results.json"
REFERENCES = DATA / "eval-dashboard-references.json"
PAGE = ROOT / "static" / "eval-dashboard.html"
MAX_BODY = 16_384
log = logging.getLogger("eval-dashboard")
run_lock = threading.Lock()

_STOP_WORDS = set(
    [
        "и",
        "в",
        "во",
        "не",
        "что",
        "он",
        "на",
        "я",
        "с",
        "со",
        "как",
        "а",
        "то",
        "все",
        "она",
        "так",
        "его",
        "но",
        "да",
        "ты",
        "к",
        "у",
        "же",
        "вы",
        "за",
        "бы",
        "по",
        "только",
        "ее",
        "мне",
        "было",
        "вот",
        "от",
        "меня",
        "еще",
        "нет",
        "о",
        "из",
        "ему",
        "теперь",
        "когда",
        "даже",
        "ну",
        "вдруг",
        "ли",
        "если",
        "уже",
        "или",
        "ни",
        "быть",
        "был",
        "него",
        "до",
        "вас",
        "нибудь",
        "опять",
        "уж",
        "вам",
        "ведь",
        "там",
        "потом",
        "себя",
        "ничего",
        "ей",
        "может",
        "они",
        "тут",
        "где",
        "есть",
        "надо",
        "ней",
        "для",
        "мы",
        "тебя",
        "их",
        "чем",
        "была",
        "сам",
        "чтоб",
        "без",
        "будто",
        "чего",
        "раз",
        "тоже",
        "себе",
        "под",
        "будет",
        "ж",
        "тогда",
        "кто",
        "этот",
        "того",
        "потому",
        "этого",
        "какой",
        "совсем",
        "ним",
        "здесь",
        "этом",
        "один",
        "почти",
        "мой",
        "тем",
        "чтобы",
        "нее",
        "сейчас",
        "были",
        "куда",
        "зачем",
        "всех",
        "никогда",
        "можно",
        "при",
        "этом",
        "разный",
        "этот",
        "эта",
        "эти",
        "это",
        "какой",
        "который",
        "которая",
        "которые",
        "нужен",
        "нужна",
        "нужно",
        "хочу",
        "ищу",
        "подобрать",
        "подберите",
    ]
)


def relevance_score(question: str, answer: str) -> float:
    """Keyword coverage heuristic, not a semantic or factual confidence score."""

    def tokens(text: str) -> set[str]:
        words = re.findall(r"[a-zа-яё0-9]+", text.casefold())
        result = set()
        for word in words:
            if len(word) < 3 or word in _STOP_WORDS or word.isdigit():
                continue
            # Basic Russian/English suffix trimming handles common inflections.
            for suffix in sorted(
                (
                    "иями",
                    "ями",
                    "ами",
                    "ого",
                    "ему",
                    "ому",
                    "ыми",
                    "ими",
                    "ать",
                    "ять",
                    "ить",
                    "ing",
                    "ed",
                    "ов",
                    "ев",
                    "ам",
                    "ям",
                    "ах",
                    "ях",
                    "ой",
                    "ей",
                    "ом",
                    "ем",
                    "ый",
                    "ий",
                    "ая",
                    "яя",
                    "ое",
                    "ее",
                    "ые",
                    "ие",
                    "а",
                    "я",
                    "ы",
                    "и",
                    "у",
                    "ю",
                    "е",
                    "о",
                    "s",
                ),
                key=len,
                reverse=True,
            ):
                if len(word) - len(suffix) >= 3 and word.endswith(suffix):
                    word = word[: -len(suffix)]
                    break
            result.add(word)
        return result

    terms = tokens(question)
    if not terms:
        return 0.0
    return len(terms & tokens(answer)) / len(terms)


def _json(path: Path, fallback: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return fallback


def tests() -> list[dict[str, Any]]:
    cases = json.loads(PUBLIC.read_text(encoding="utf-8"))
    result: list[dict[str, Any]] = []
    for index, case in enumerate(cases, 1):
        result.append(
            {
                "id": f"public-{index:02}",
                "name": case["name"],
                "source": "Сценарий команды",
                "category": "Публичный сценарий",
                "page": case.get("page", ""),
                "turns": case["turns"],
            }
        )
    if CHATS.is_dir():
        for case in real_sample(CHATS):
            name = case["name"]
            result.append(
                {
                    "id": "chat-" + name.split(" ", 1)[0].lstrip("#"),
                    "name": name,
                    "source": "Маскированный чат поддержки",
                    "category": name.split(" ", 1)[-1],
                    "page": case.get("page", ""),
                    "turns": case["turns"],
                }
            )
    return result


def plan32_ids() -> list[str]:
    """Stable 32-question set: 15 team-scenario turns plus 17 balanced chat samples."""
    all_cases = tests()
    public = [case for case in all_cases if case["id"].startswith("public-")]
    chats = [case for case in all_cases if case["id"].startswith("chat-")]
    by_category: dict[str, list[dict[str, Any]]] = {}
    for case in chats:
        by_category.setdefault(case["category"], []).append(case)
    chat_count = 17
    categories = list(by_category.values())
    if not categories:
        raise RuntimeError("Нет тестов, полученных из чатов поддержки")
    each, extra = divmod(chat_count, len(categories))
    selected_chats = [
        case for i, group in enumerate(categories) for case in group[: each + (i < extra)]
    ]
    selected = public + selected_chats
    if sum(len(case["turns"]) for case in selected) != 32:
        raise RuntimeError("Набор плана должен содержать ровно 32 вопроса")
    return [case["id"] for case in selected]


def _read_store() -> dict[str, Any]:
    results = _json(RESULTS, {})
    for run in results.values():
        for case in run.get("tests", []):
            for turn in case.get("turns", []):
                if "relevance" not in turn:
                    turn["relevance"] = round(
                        relevance_score(turn.get("question", ""), turn.get("answer", "")), 4
                    )
    return {"references": _json(REFERENCES, {}), "results": results}


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _check_answer(expect: dict[str, Any], output: dict[str, Any]) -> list[str]:
    problems = check(expect, output)
    if not output.get("messages"):
        problems.append("нет текста ответа")
    if any(
        not isinstance(message.get("text"), str) or not message["text"].strip()
        for message in output.get("messages", [])
    ):
        problems.append("пустой ответ")
    return list(dict.fromkeys(problems))


def _run_one(agent: Agent, case: dict[str, Any], run_id: str) -> dict[str, Any]:
    sessions = Sessions()
    sid = f"eval:{run_id}:{case['id']}"
    turns: list[dict[str, Any]] = []
    for index, turn in enumerate(case["turns"]):
        answer = reply(agent, sessions.get(sid), sid, turn["say"], case.get("page", ""))
        problems = _check_answer(turn.get("expect", {}), answer)
        if agent.settings.fake:
            problems.append("Тестовый режим: результат не проверяет живую модель")
        turns.append(
            {
                "index": index,
                "question": turn["say"],
                "answer": "\n".join(message["text"] for message in answer["messages"]),
                "relevance": round(
                    relevance_score(
                        turn["say"], "\n".join(message["text"] for message in answer["messages"])
                    ),
                    4,
                ),
                "offers": answer["offers"],
                "quote": answer["quote"],
                "tools": answer["steps"],
                "usage": answer["usage"],
                "status": "demo" if agent.settings.fake else "fail" if problems else "pass",
                "checks": problems,
                "error": answer["error"],
            }
        )
    return {"id": case["id"], "turns": turns}


def run_cases(ids: list[str] | None = None) -> dict[str, Any]:
    if not run_lock.acquire(blocking=False):
        raise RuntimeError("Проверка уже выполняется")
    started = time.monotonic()
    run_id = uuid4().hex[:10]
    try:
        settings = config.load()
        if not settings.fake and (not settings.llm_url or not settings.llm_key):
            raise RuntimeError("Для живого прогона настройте LLM_URL и LLM_KEY в .env")
        model = OpenAICompatible(settings.llm_url, settings.llm_key) if settings.llm_url else None
        agent = Agent(settings, Usage(":memory:"), model)
        selected = [case for case in tests() if ids is None or case["id"] in ids]
        if not selected:
            raise ValueError("Не выбрано ни одного теста")
        result: dict[str, Any] = {
            "id": run_id,
            "created_at": datetime.now(UTC).isoformat(),
            "model": settings.model_strong or settings.model_cheap or "не задана",
            "fake": settings.fake,
            "state": "running",
            "progress": {
                "completed_cases": 0,
                "total_cases": len(selected),
                "completed_turns": 0,
                "total_turns": sum(len(case["turns"]) for case in selected),
            },
            "tests": [],
            "summary": {
                "cases": 0,
                "turns": 0,
                "passed": 0,
                "failed": 0,
                "demo": 0,
                "seconds": 0,
                "rub": 0,
                "tokens": 0,
            },
        }
        stored = _json(RESULTS, {})
        stored[run_id] = result
        _write_json(RESULTS, stored)
        for case in selected:
            try:
                result["tests"].append(_run_one(agent, case, run_id))
            except Exception as error:
                log.exception("evaluation case failed: %s", case["id"])
                result["tests"].append(
                    {
                        "id": case["id"],
                        "turns": [],
                        "error": f"{type(error).__name__}: {error}"[:300],
                    }
                )
            all_turns = [turn for outcome in result["tests"] for turn in outcome["turns"]]
            result["progress"]["completed_cases"] = len(result["tests"])
            result["progress"]["completed_turns"] = len(all_turns)
            result["elapsed_ms"] = round((time.monotonic() - started) * 1000)
            result["summary"] = {
                "cases": len(result["tests"]),
                "turns": len(all_turns),
                "passed": sum(turn["status"] == "pass" for turn in all_turns),
                "failed": sum(turn["status"] == "fail" for turn in all_turns),
                "demo": sum(turn["status"] == "demo" for turn in all_turns),
                "seconds": round(sum(turn["usage"]["ms"] for turn in all_turns) / 1000, 1),
                "rub": round(sum(turn["usage"]["rub"] for turn in all_turns), 4),
                "tokens": sum(turn["usage"]["in"] + turn["usage"]["out"] for turn in all_turns),
            }
            stored[run_id] = result
            _write_json(RESULTS, stored)
        result["state"] = "complete"
        result["elapsed_ms"] = round((time.monotonic() - started) * 1000)
        stored[run_id] = result
        _write_json(RESULTS, stored)
        return result
    finally:
        run_lock.release()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, code: int, data: Any) -> None:
        self._send(
            code,
            json.dumps(data, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _body(self) -> dict[str, Any]:
        size = int(self.headers.get("Content-Length", "0"))
        if size < 1 or size > MAX_BODY:
            raise ValueError("Неверный размер запроса")
        value = json.loads(self.rfile.read(size))
        if not isinstance(value, dict):
            raise ValueError("Ожидался JSON-объект")
        return value

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/evals":
            settings = config.load()
            store = _read_store()
            self._send_json(
                200,
                {
                    "tests": tests(),
                    "plan32_ids": plan32_ids(),
                    **store,
                    "mode": "fake" if settings.fake else "live",
                    "model": settings.model_strong or settings.model_cheap or "не задана",
                    "references_available_in_source": False,
                },
            )
        elif path == "/api/evals/progress":
            stored = _json(RESULTS, {})
            active = next(
                (
                    run
                    for run in sorted(
                        stored.values(), key=lambda item: item.get("created_at", ""), reverse=True
                    )
                    if run.get("state") == "running"
                ),
                None,
            )
            self._send_json(
                200,
                {
                    "active": {
                        key: active[key]
                        for key in ("id", "created_at", "model", "state", "progress", "summary")
                        if key in active
                    }
                    if active
                    else None
                },
            )
        elif path == "/health":
            self._send_json(200, {"ok": True})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._body()
            if path == "/api/evals/run":
                ids = body.get("ids")
                if ids is not None and (
                    not isinstance(ids, list) or any(not isinstance(item, str) for item in ids)
                ):
                    raise ValueError("ids должен быть списком строк")
                self._send_json(200, run_cases(ids))
            elif path == "/api/evals/review":
                test_id, index = body.get("id"), body.get("index")
                verdict, note = body.get("verdict"), body.get("note", "")
                known = {case["id"] for case in tests()}
                if (
                    test_id not in known
                    or not isinstance(index, int)
                    or index < 0
                    or verdict not in ("approve", "disapprove")
                    or not isinstance(note, str)
                    or len(note) > 1000
                ):
                    raise ValueError("Неверная оценка")
                reviews = _json(REFERENCES, {})
                reviews.setdefault(test_id, {}).setdefault("_review", {})[str(index)] = {
                    "verdict": verdict,
                    "note": note.strip(),
                }
                _write_json(REFERENCES, reviews)
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"error": "not found"})
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json(400, {"error": str(error)})
        except RuntimeError as error:
            self._send_json(409, {"error": str(error)})
        except Exception:
            log.exception("evaluation dashboard request failed")
            self._send_json(500, {"error": "Не удалось обработать запрос"})

    def log_message(self, fmt: str, *args: Any) -> None:
        log.info("%s %s", self.address_string(), fmt % args)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    stored = _json(RESULTS, {})
    abandoned = False
    for result in stored.values():
        if result.get("state") == "running":
            result["state"] = "interrupted"
            result["interrupted_at"] = datetime.now(UTC).isoformat()
            abandoned = True
    if abandoned:
        _write_json(RESULTS, stored)
    server = ThreadingHTTPServer(("127.0.0.1", 8090), Handler)
    log.info("локальная панель тестов: http://127.0.0.1:8090")
    server.serve_forever()


if __name__ == "__main__":
    main()
