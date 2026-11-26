"""Образцы навыков: skills/evals/<навык>/*.json. Правишь .md навыка — прогоняешь образцы.

    ./.venv/bin/python -m agent.evals          выбор навыка, бесплатно (так же в тестах)
    ./.venv/bin/python -m agent.evals --live   ответы настоящей модели: тратит токены

Образец: {"request": {поля Request поверх шаблона}, "expect": {"skill", "kinds", "contains",
"forbid"}}.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

from agent import config, skills
from agent.core import Agent, Request
from agent.llm import OpenAICompatible
from agent.usage import Usage

EVALS = skills.SKILLS / "evals"
TEMPLATE: dict[str, Any] = {"kind": "message", "text": "", "user_id": 1, "budget_key": "eval"}


def cases() -> list[tuple[Path, dict[str, Any]]]:
    return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in sorted(EVALS.glob("*/*.json"))]


def request(case: dict[str, Any]) -> Request:
    return Request(**{**TEMPLATE, **case["request"]})


def check_selection(case: dict[str, Any]) -> list[str]:
    req = request(case)
    found = skills.select(req.kind, req.text)
    want = case["expect"].get("skill")
    got = found.id if found else None
    return [] if got == want else [f"навык {got}, ожидался {want}"]


def check_result(case: dict[str, Any], res: dict[str, Any]) -> list[str]:
    expect = case["expect"]
    problems = [f"ошибка {res['error']}"] if res["error"] else []
    kinds = {m["kind"] for m in res["messages"]}
    problems += [f"нет сообщения вида {k}" for k in expect.get("kinds", []) if k not in kinds]
    text = json.dumps(res["messages"], ensure_ascii=False).lower()
    problems += [f"нет «{w}»" for w in expect.get("contains", []) if w.lower() not in text]
    problems += [f"есть запрещённое «{w}»" for w in expect.get("forbid", []) if w.lower() in text]
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="звать настоящую модель (платно)")
    parser.add_argument("--only", default="", help="только навык, например faq")
    args = parser.parse_args()
    settings = config.load()
    agent = None
    if args.live:
        if not settings.llm_url:
            print("LLM_URL не задан")
            return 2
        agent = Agent(
            dataclasses.replace(settings, fake=False),
            Usage(":memory:"),
            OpenAICompatible(settings.llm_url, settings.llm_key),
        )
    failed = 0
    for path, case in cases():
        if args.only and path.parent.name != args.only:
            continue
        problems = check_selection(case)
        if agent is not None and not problems:
            res = agent.handle(request(case))
            problems = check_result(case, res)
            used = res["usage"]
            print(f"  {path.parent.name}/{path.stem}: in={used['in']} out={used['out']}")
        failed += bool(problems)
        mark = "ok  " if not problems else "FAIL"
        print(
            f"{mark} {path.parent.name}/{path.stem}"
            + ("" if not problems else ": " + "; ".join(problems))
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
