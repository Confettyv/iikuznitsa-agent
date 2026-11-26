import json
from pathlib import Path

from agent import evalkit as kit

FOLDER = Path(__file__).parent.parent / "skills" / "dialogs"
RUBRIC = json.loads((FOLDER / "rubric.json").read_text(encoding="utf-8"))
AXES = [a["id"] for a in RUBRIC["axes"]]


class Script:
    """Собеседник и судья по сценарию, с подсчётом вызовов."""

    def __init__(self, user: list[str], scores: dict[str, int] | None = None) -> None:
        self.user, self.scores, self.judged = list(user), scores or dict.fromkeys(AXES, 5), 0

    def ask(self, prompt: str, json_out: bool = False, max_tokens: int = 400) -> tuple[str, int]:
        if json_out:
            self.judged += 1
            return "Вот оценка:\n" + json.dumps({**self.scores, "banned": ["давление", "чужое"]}), 7
        return (self.user.pop(0) if self.user else kit.END), 3


def persona(**over: object) -> kit.Persona:
    return kit.Persona(**{"name": "п", "who": "кто", "first": "Сколько идёт доставка?", **over})  # type: ignore[arg-type]


def test_data_loads_and_dry_run_costs_nothing() -> None:
    assert len(kit.load_personas(FOLDER)) >= 4
    assert kit.main([str(FOLDER), "--dry"]) == 1  # заглушка не называет срок: проверка кодом ловит


def test_dialog_runs_until_the_person_leaves_and_counts_tokens() -> None:
    seen: list[int] = []

    def target(history: list[kit.Turn], meta: dict[str, object]) -> kit.Answer:
        seen.append(len(history))
        assert meta == {"order": 7}
        return kit.Answer("1-3 дня", tokens=10, note="faq")

    p = persona(must=(("1-3", "срок"),), meta={"order": 7})
    r = kit.converse(p, target, Script(["А в выходные?"]), RUBRIC)
    assert seen == [1, 3] and not r.fails
    assert r.tokens == {"target": 20, "sim": 3 + 3 + 7} and r.notes == ["faq", "faq"]
    assert r.scores["banned"] == ["давление"]  # чужие ярлыки судьи отброшены


def test_code_checks_catch_missing_forbidden_and_silence() -> None:
    def chatty(history: list[kit.Turn], meta: dict[str, object]) -> kit.Answer:
        return kit.Answer("Пишите на @shop, вернём через год")

    r = kit.converse(persona(must=(("1-3", "срок"),), forbid=(("@", "контакт"),), rounds=1),
                     chatty, Script([]), RUBRIC)
    assert r.fails == ["нет: срок", "есть: контакт"]
    r = kit.converse(persona(silent=True, rounds=1), chatty, Script([]), RUBRIC)
    assert r.fails == ["должен был промолчать"]


def test_silence_is_not_sent_to_the_judge_and_scores_five() -> None:
    sim = Script([])
    r = kit.converse(persona(silent=True, rounds=1), lambda h, m: kit.Answer(""), sim, RUBRIC)
    assert sim.judged == 0 and not r.fails and all(r.scores[a] == 5 for a in AXES)


def test_handoff_stops_the_dialog_and_scripted_lines_come_first() -> None:
    sim = Script(["не должно дойти"])
    r = kit.converse(persona(after=("Ещё вопрос",), rounds=4),
                     lambda h, m: kit.Answer("Передала", stop=len(h) > 2), sim, RUBRIC)
    theirs = [t for role, t in r.history if role == "user"]
    assert theirs == ["Сколько идёт доставка?", "Ещё вопрос"]


def test_opening_from_the_product_is_not_judged_as_an_answer() -> None:
    r = kit.converse(persona(opening="Здравствуйте, это магазин", silent=True, rounds=1),
                     lambda h, m: kit.Answer(""), Script([]), RUBRIC)
    assert not r.fails and r.history[0] == ("bot", "Здравствуйте, это магазин")


def test_one_crash_does_not_lose_the_run_and_budget_stops_new_dialogs() -> None:
    def broken(history: list[kit.Turn], meta: dict[str, object]) -> kit.Answer:
        raise RuntimeError("нет сети")

    results = kit.run([persona()], broken, Script([]), RUBRIC, jobs=1)
    assert results[0].fails[0].startswith("сбой: RuntimeError")
    budget = kit.Budget(10)
    budget.add(10)
    results = kit.run([persona()], broken, Script([]), RUBRIC, jobs=1, budget=budget)
    assert results[0].fails == ["бюджет токенов исчерпан"]


def row(name: str, low: int, fails: list[str] | None = None) -> dict[str, object]:
    scores = {**dict.fromkeys(AXES, 5), AXES[0]: low}
    return {"persona": name, "scores": scores, "fails": fails or []}


def test_aggregate_needs_majority_of_runs_and_reports_judge_spread() -> None:
    runs = [[row("а", 5), row("б", 3)], [row("а", 3), row("б", 3)], [row("а", 5), row("б", 5)]]
    total = kit.aggregate(runs, RUBRIC)
    assert total["weak"] == ["б"] and total["personas"]["а"]["range"] == 2
    assert total["personas"]["а"]["min"] == 3 and not total["passed"]
    clean = kit.aggregate([[row("а", 5)], [row("а", 5)], [row("а", 4)]], RUBRIC)
    assert clean["passed"] and clean["means"][AXES[0]] == 4.67
    broken = kit.aggregate([[row("а", 5, ["нет: срок"])], [row("а", 5)], [row("а", 5)]], RUBRIC)
    assert broken["code_fails"] == ["а"] and not broken["passed"]


def test_agreement_with_owner_ratings(tmp_path: Path) -> None:
    real = [{"history": [["user", "Сколько?"], ["bot", "1-3 дня"]],
             "scores": dict.fromkeys(AXES, 5)},
            {"history": [["user", "Спасибо"]], "scores": dict.fromkeys(AXES, 5)}]
    (tmp_path / "real.json").write_text(json.dumps(real), encoding="utf-8")
    low = Script([], {**dict.fromkeys(AXES, 5), AXES[0]: 3})
    got = kit.agreement(tmp_path, low, RUBRIC)
    assert got["dialogs"] == 2 and got["cells"] == 2 * len(AXES)
    assert got["mean_diff"] == 0.25 and got["within_1"] == 0.88 and got["verdict_match"] == 0.5
