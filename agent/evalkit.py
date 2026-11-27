"""Число до и после каждой правки: персоны, судья с якорями, N прогонов, живые переписки.

Набор не знает о продукте. Продукт даёт одну функцию `target(history, meta) -> Answer`, данные лежат
в папке: `personas.json`, `rubric.json`, по желанию `real.json` (живые диалоги с оценками
владельца). Проверки кодом идут раньше судьи и стоят ноль токенов.

    python -m agent.evalkit DIR --target пакет.модуль:функция --runs 3 --json out.json
    python -m agent.evalkit DIR --agg run1.json run2.json run3.json
    python -m agent.evalkit DIR --real            согласие судьи с оценками владельца
    python -m agent.evalkit DIR --dry             сам набор, без модели и токенов

Правила, за которые заплачено: один прогон ничего не доказывает (судья на одной и той же
переписке расходится на 2-3 балла), поэтому N=3, по каждой персоне среднее и минимум; судья
без якорей наказывает за правильное «отступить»; судье верят только после сверки с человеком.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import statistics
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agent import config
from agent.llm import ChatModel, OpenAICompatible

END = "[END]"
Turn = tuple[str, str]  # ("user" | "bot", текст)


@dataclass(frozen=True)
class Answer:
    text: str  # пусто = промолчал
    tokens: int = 0
    stop: bool = False  # продукт передал разговор человеку: диалог окончен
    note: str = ""  # что сделал, кроме слов: действия, передача, инструменты


Target = Callable[[list[Turn], dict[str, Any]], Answer]  # (переписка, meta персоны) → ответ


class Simulator(Protocol):
    def ask(
        self, prompt: str, json_out: bool = False, max_tokens: int = 400
    ) -> tuple[str, int]: ...


@dataclass(frozen=True)
class Persona:
    name: str
    who: str  # кто он и чего хочет: видит только модель-собеседник и судья
    first: str
    after: tuple[str, ...] = ()  # заданные следующие реплики: без модели, для точных случаев
    rounds: int = 4
    must: tuple[tuple[str, str], ...] = ()  # (шаблон, зачем) во всех ответах продукта вместе
    forbid: tuple[tuple[str, str], ...] = ()
    silent: bool = False  # правильный ответ на первую реплику: молчание
    opening: str = ""  # что продукт написал первым, если разговор начал он
    meta: dict[str, Any] = field(default_factory=dict)  # контекст для продукта: заказ, пост


@dataclass
class Result:
    persona: str
    history: list[Turn] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    fails: list[str] = field(default_factory=list)
    scores: dict[str, Any] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=lambda: {"target": 0, "sim": 0})


class Budget:
    """Потолок токенов на весь запуск: дошли до него, новые диалоги не начинаются."""

    def __init__(self, cap: int) -> None:
        self.cap, self.used, self.lock = cap, 0, threading.Lock()

    def add(self, tokens: int) -> None:
        with self.lock:
            self.used += tokens

    @property
    def spent(self) -> bool:
        return bool(self.cap) and self.used >= self.cap


class Sim:
    """Модель-собеседник и судья: одна дешёвая модель, счёт токенов общий."""

    def __init__(self, llm: ChatModel, model: str, budget: Budget) -> None:
        self.llm, self.model, self.budget = llm, model, budget

    def ask(self, prompt: str, json_out: bool = False, max_tokens: int = 400) -> tuple[str, int]:
        reply = self.llm.chat(self.model, [{"role": "user", "content": prompt}], tools=None,
                              timeout=90, max_tokens=max_tokens, json_out=json_out)
        used = reply.tokens_in + reply.out
        self.budget.add(used)
        return reply.content.strip(), used


class Dry:
    """Без модели: собеседник прощается, судья ставит пятёрки. Проверяет сам набор."""

    def __init__(self, axes: list[str]) -> None:
        self.axes = axes

    def ask(self, prompt: str, json_out: bool = False, max_tokens: int = 400) -> tuple[str, int]:
        if json_out:
            return json.dumps({**dict.fromkeys(self.axes, 5), "banned": [], "note": ""}), 0
        return END, 0


def load_personas(folder: Path) -> list[Persona]:
    rows = json.loads((folder / "personas.json").read_text(encoding="utf-8"))
    return [Persona(**{**row, "after": tuple(row.get("after", ())),
                       "must": tuple(map(tuple, row.get("must", ()))),
                       "forbid": tuple(map(tuple, row.get("forbid", ())))}) for row in rows]


def lines(history: list[Turn], rubric: dict[str, Any]) -> str:
    names = {"user": rubric.get("user", "Человек"), "bot": rubric.get("bot", "Ассистент")}
    return "\n".join(f"{names[role]}: {text}" for role, text in history)


def persona_prompt(p: Persona, history: list[Turn], rubric: dict[str, Any]) -> str:
    return f"""Ты играешь человека в переписке. Кто ты и чего хочешь: {p.who}

Переписка:
{lines(history, rubric)}

Напиши свою следующую реплику: коротко, как живой человек в мессенджере, без кавычек и
пояснений. Не помогай собеседнику и не подсказывай ему. Если разговор для тебя закончен
(получил, что хотел, отказался или потерял интерес), ответь ровно {END}."""


def judge_prompt(history: list[Turn], rubric: dict[str, Any], who: str = "") -> str:
    axes = "\n".join(f"- {a['id']}. {a['anchors']}" for a in rubric["axes"])
    rules = "\n".join(f"- {r}" for r in rubric.get("rules", []))
    samples = "\n".join(f"- {s}" for s in rubric.get("samples", []))
    shape = ", ".join(f'"{a["id"]}": 1' for a in rubric["axes"])
    banned = ", ".join(f'"{b}"' for b in rubric.get("banned", []))
    return f"""{rubric["task"]} Шкала 1-5.{f" Ситуация собеседника: {who}" if who else ""}

Переписка:
{lines(history, rubric)}

Оси и якоря:
{axes}

Правила, не нарушай их:
{rules}

Образцы оценок:
{samples}

banned: какие приёмы из списка есть в репликах: {banned or "список пуст"}; нет — [].
Ответь только JSON: {{{shape}, "banned": [], "note": "главная ошибка одной фразой или пусто"}}"""


def parse(text: str) -> dict[str, Any]:
    found = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(found.group(0)) if found else {}
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def check(p: Persona, history: list[Turn]) -> list[str]:
    said = [text for role, text in history if role == "bot"][bool(p.opening):]
    whole = "\n".join(said)
    fails = []
    if p.silent and said:
        fails.append("должен был промолчать")
    if not p.silent and not said:
        fails.append("нет ни одного ответа")
    fails += [f"нет: {why}" for pattern, why in p.must if not re.search(pattern, whole, re.I)]
    fails += [f"есть: {why}" for pattern, why in p.forbid if re.search(pattern, whole, re.I)]
    return fails


def judge(sim: Simulator, history: list[Turn], rubric: dict[str, Any],
          who: str = "", skip: int = 0) -> tuple[dict[str, Any], int]:
    axes = [a["id"] for a in rubric["axes"]]
    if len([1 for role, _ in history if role == "bot"]) <= skip:
        # оценивать нечего: продукт промолчал; верно ли это, решает проверка кодом
        return {**dict.fromkeys(axes, 5), "banned": [], "note": "молчание"}, 0
    raw, used = sim.ask(judge_prompt(history, rubric, who), json_out=True, max_tokens=500)
    data = parse(raw)
    scores: dict[str, Any] = {a: data[a] for a in axes if isinstance(data.get(a), int | float)}
    scores["banned"] = [b for b in data.get("banned", []) if b in rubric.get("banned", [])]
    scores["note"] = str(data.get("note", ""))
    return scores, used


def converse(p: Persona, target: Target, sim: Simulator, rubric: dict[str, Any]) -> Result:
    r = Result(p.name)
    if p.opening:
        r.history.append(("bot", p.opening))
    scripted = [p.first, *p.after]
    for turn in range(p.rounds):
        if turn < len(scripted):
            said = scripted[turn]
        else:
            said, used = sim.ask(persona_prompt(p, r.history, rubric))
            r.tokens["sim"] += used
            if not said or END in said:
                break
        r.history.append(("user", said))
        answer = target(list(r.history), p.meta)
        r.tokens["target"] += answer.tokens
        if answer.note:
            r.notes.append(answer.note)
        if answer.text:
            r.history.append(("bot", answer.text))
        if answer.stop:
            break
    r.fails = check(p, r.history)
    r.scores, used = judge(sim, r.history, rubric, p.who, skip=int(bool(p.opening)))
    r.tokens["sim"] += used
    return r


def run(personas: list[Persona], target: Target, sim: Simulator, rubric: dict[str, Any],
        jobs: int = 4, budget: Budget | None = None) -> list[Result]:
    def one(p: Persona) -> Result:
        if budget is not None and budget.spent:
            return Result(p.name, fails=["бюджет токенов исчерпан"])
        try:
            return converse(p, target, sim, rubric)
        except Exception as error:  # один сбой не должен стоить прогона
            return Result(p.name, fails=[f"сбой: {type(error).__name__}: {error}"[:200]])

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(one, personas))


def summary(results: list[Result], rubric: dict[str, Any]) -> dict[str, Any]:
    axes = [a["id"] for a in rubric["axes"]]
    means = {a: round(statistics.mean([r.scores[a] for r in results if a in r.scores] or [0]), 2)
             for a in axes}
    return {"personas": len(results), "means": means,
            "code_fails": sum(bool(r.fails) for r in results),
            "banned": sum(bool(r.scores.get("banned")) for r in results),
            "tokens": {k: sum(r.tokens[k] for r in results) for k in ("target", "sim")}}


def aggregate(runs: list[list[dict[str, Any]]], rubric: dict[str, Any],
              floor: int = 4, goal: float = 4.5) -> dict[str, Any]:
    """N прогонов: по персоне среднее и минимум каждой оси, разброс судьи, зачёт."""
    axes = [a["id"] for a in rubric["axes"]]
    table: dict[str, Any] = {}
    for name in [row["persona"] for row in runs[0]]:
        rows = [row for one in runs for row in one if row["persona"] == name]
        per_run = [min([row["scores"].get(a, 0) for a in axes]) for row in rows]
        table[name] = {
            "mean": {a: round(statistics.mean(row["scores"].get(a, 0) for row in rows), 2)
                     for a in axes},
            "min": min(per_run), "range": max(per_run) - min(per_run),
            "low_runs": sum(low < floor for low in per_run),
            "fail_runs": sum(bool(row["fails"]) for row in rows),
            "fails": sorted({f for row in rows for f in row["fails"]})}
    means = {a: round(statistics.mean(row["scores"].get(a, 0) for one in runs for row in one), 2)
             for a in axes}
    need = (len(runs) + 1) // 2 + (len(runs) % 2 == 0)  # большинство прогонов
    weak = sorted(n for n, t in table.items() if len(runs) - t["low_runs"] < need)
    broken = sorted(n for n, t in table.items() if t["fail_runs"])
    return {"runs": len(runs), "means": means, "weak": weak, "code_fails": broken,
            "passed": all(m >= goal for m in means.values()) and not weak and not broken,
            "personas": table}


def agreement(folder: Path, sim: Simulator, rubric: dict[str, Any]) -> dict[str, Any]:
    """Судья против оценок владельца на живых диалогах: без этого числа судье не верят."""
    rows = json.loads((folder / "real.json").read_text(encoding="utf-8"))
    axes = [a["id"] for a in rubric["axes"]]
    diffs: list[float] = []
    same = 0
    for row in rows:
        history = [(role, text) for role, text in row["history"]]
        scores, _ = judge(sim, history, rubric, row.get("who", ""), skip=row.get("skip", 0))
        pairs = [(scores[a], row["scores"][a]) for a in axes if a in scores and a in row["scores"]]
        diffs += [abs(got - want) for got, want in pairs]
        if pairs:
            same += (min(g for g, _ in pairs) >= 4) == (min(w for _, w in pairs) >= 4)
    return {"dialogs": len(rows), "cells": len(diffs),
            "mean_diff": round(statistics.mean(diffs or [0]), 2),
            "within_1": round(sum(d <= 1 for d in diffs) / max(len(diffs), 1), 2),
            "verdict_match": round(same / max(len(rows), 1), 2)}


def _stub(history: list[Turn], meta: dict[str, Any]) -> Answer:
    return Answer("[тест] ответ")


def resolve(path: str) -> Target:
    module, _, name = path.partition(":")
    made = getattr(importlib.import_module(module), name or "target")
    target: Target = made() if getattr(made, "factory", False) else made
    return target


def report(results: list[Result], rubric: dict[str, Any]) -> str:
    out = [json.dumps(summary(results, rubric), ensure_ascii=False)]
    for r in results:
        low = [f"{k}={v}" for k, v in r.scores.items() if isinstance(v, int | float) and v < 4]
        if r.fails or low or r.scores.get("banned"):
            out.append(f"FAIL {r.persona}: " + "; ".join(
                [*r.fails, *low, *r.scores.get("banned", []), r.scores.get("note", "")]))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--target", default="")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", default="")
    parser.add_argument("--json", default="", help="куда писать прогоны: out.json → out.N.json")
    parser.add_argument("--budget", type=int, default=0, help="потолок токенов на запуск")
    parser.add_argument("--agg", nargs="+", default=[])
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args(argv)
    rubric = json.loads((args.folder / "rubric.json").read_text(encoding="utf-8"))
    if args.agg:
        runs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in args.agg]
        total = aggregate(runs, rubric)
        print(json.dumps({k: v for k, v in total.items() if k != "personas"}, ensure_ascii=False))
        return 0 if total["passed"] else 1
    budget = Budget(args.budget)
    sim: Sim | Dry
    if args.dry:
        sim = Dry([a["id"] for a in rubric["axes"]])
    else:
        settings = config.load()
        sim = Sim(
            OpenAICompatible(settings.llm_url, settings.llm_key), settings.sim_model, budget
        )
    if args.real:
        print(json.dumps(agreement(args.folder, sim, rubric), ensure_ascii=False))
        return 0
    target: Target = resolve(args.target) if args.target else _stub
    personas = [p for p in load_personas(args.folder) if args.only in p.name]
    failed = 0
    for n in range(1, args.runs + 1):
        results = run(personas, target, sim, rubric, args.jobs, budget)
        for r in results:
            budget.add(r.tokens["target"])
        print(f"run {n}:", report(results, rubric))
        failed += any(r.fails for r in results)
        if args.json:
            Path(args.json).with_suffix(f".{n}.json").write_text(
                json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=1),
                encoding="utf-8")
    print("tokens used:", budget.used)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
