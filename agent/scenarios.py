import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from agent import config
from agent.core import Agent
from agent.llm import OpenAICompatible
from agent.usage import Usage
from agent.web import Sessions, reply

PUBLIC = Path(__file__).resolve().parent.parent / "skills" / "scenarios.json"
LINE = re.compile(r"^#(\d+) \[([^]]+)\] \[([^]]*)\] (.+)$")
PER_CATEGORY: dict[str, tuple[int, dict[str, Any]]] = {
    "Просто цена конкретного товара": (8, {"tools": ["search_products"]}),
    "Прочее (покупка)": (7, {}),
    "Госзакупки / процедуры": (5, {"kinds": ["handoff"]}),
    "Счет / КП как документ (с реквизитами)": (4, {"kinds": ["handoff"]}),
    "Доступность вендора (можно ли купить)": (3, {"tools": ["search_products"]}),
    "Физлицо / самозанятый / срок": (3, {}),
}


def real_sample(chats: Path) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for file in sorted(chats.glob("*.txt")):
        for line in file.read_text(encoding="utf-8").splitlines():
            if m := LINE.match(line.strip()):
                by_cat.setdefault(m[2], []).append(
                    {"name": f"#{m[1]} {m[2]}", "page": m[3], "say": m[4][:600]}
                )
    rnd = random.Random(26)
    return [
        {**c, "turns": [{"say": c["say"], "expect": expect}]}
        for cat, (n, expect) in PER_CATEGORY.items()
        for c in rnd.sample(by_cat[cat], n)
    ]


def check(expect: dict[str, Any], out: dict[str, Any]) -> list[str]:
    bad: list[str] = []
    tools = {s["tool"] for s in out["steps"]}
    kinds = {m["kind"] for m in out["messages"]}
    text = " ".join(m["text"] for m in out["messages"]).lower()
    if out["error"]:
        bad.append(f"ошибка {out['error']['code']}")
    bad += [f"не вызван {t}" for t in expect.get("tools", []) if t not in tools]
    bad += [f"нет ответа вида {k}" for k in expect.get("kinds", []) if k not in kinds]
    bad += [f"нет «{w}»" for w in expect.get("contains", []) if w.lower() not in text]
    bad += [f"есть «{w}»" for w in expect.get("forbid", []) if w.lower() in text]
    if expect.get("offers") and not out["offers"]:
        bad.append("нет карточек")
    if expect.get("quote") and not out["quote"]:
        bad.append("нет КП")
    if (cap := expect.get("quote_max")) and out["quote"] and out["quote"]["total"] > cap:
        bad.append(f"КП дороже {cap}")
    if (n := expect.get("max_questions")) and text.count("?") > n:
        bad.append(f"вопросов больше {n}")
    return bad


def run(agent: Agent, case: dict[str, Any]) -> dict[str, Any]:
    sessions = Sessions()
    sid = case["name"]
    turns = []
    for turn in case["turns"]:
        out = reply(agent, sessions.get(sid), sid, turn["say"], case.get("page", ""))
        turns.append(
            {
                "say": turn["say"],
                "answer": [m["text"] for m in out["messages"]],
                "offers": [(o["id"], o["price"]) for o in out["offers"]],
                "quote": out["quote"] and out["quote"]["total"],
                "tools": [s["tool"] for s in out["steps"]],
                "ms": out["usage"]["ms"],
                "tokens": out["usage"]["in"] + out["usage"]["out"],
                "usage": {k: out["usage"][k] for k in ("model", "in", "cached", "out", "tools")},
                "rub": out["usage"]["rub"],
                "bad": check(turn.get("expect", {}), out),
            }
        )
    return {"name": case["name"], "turns": turns}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", type=Path, help="папка с переписками *.txt")
    parser.add_argument("--only", default="")
    parser.add_argument("--out", type=Path, default=Path("data/scenarios.json"))
    args = parser.parse_args()
    cases = json.loads(PUBLIC.read_text(encoding="utf-8"))
    if args.real:
        cases += real_sample(args.real)
    cases = [c for c in cases if args.only in c["name"]]
    settings = config.load()
    model = OpenAICompatible(settings.llm_url, settings.llm_key) if settings.llm_url else None
    agent = Agent(settings, Usage(":memory:"), model)
    results = [run(agent, c) for c in cases]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = 0
    for r in results:
        bad = [b for t in r["turns"] for b in t["bad"]]
        ok += not bad
        ms = sum(t["ms"] for t in r["turns"])
        rub = sum(t["rub"] for t in r["turns"])
        print(f"{'ok ' if not bad else 'BAD'} {r['name'][:60]:60} {ms / 1000:5.1f} с {rub:.3f} ₽ "
              + "; ".join(bad)[:200])  # fmt: skip
    print(f"{ok}/{len(results)} без замечаний, подробно: {args.out}")
    sys.exit(0 if ok == len(results) else 1)


if __name__ == "__main__":
    main()
