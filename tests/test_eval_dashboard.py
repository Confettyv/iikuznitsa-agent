from typing import Any

from agent.config import Settings
from agent.core import Agent
from agent.eval_dashboard import _check_answer, _run_one, relevance_score
from agent.eval_dashboard import tests as dashboard_tests
from agent.usage import Usage


def test_dashboard_loads_public_and_masked_support_cases() -> None:
    cases = dashboard_tests()
    assert len(cases) == 41
    assert len({case["id"] for case in cases}) == len(cases)
    assert sum(case["source"] == "Сценарий команды" for case in cases) == 11
    assert sum(case["source"] == "Маскированный чат поддержки" for case in cases) == 30


def test_answer_checker_rejects_empty_output() -> None:
    empty: dict[str, Any] = {
        "messages": [],
        "steps": [],
        "error": None,
        "offers": [],
        "quote": None,
    }
    assert _check_answer({}, empty) == ["нет текста ответа"]


def test_dashboard_marks_fake_mode_as_demo_not_pass() -> None:
    agent = Agent(Settings(fake=True), Usage(":memory:"))
    case = {
        "id": "fake-mode-test",
        "name": "fake-mode-test",
        "turns": [{"say": "Подберите программу", "expect": {}}],
    }

    result = _run_one(agent, case, "run-test")

    assert result["turns"][0]["status"] == "demo"
    assert "Тестовый режим" in result["turns"][0]["checks"][0]


def test_relevance_score_uses_question_keyword_coverage() -> None:
    assert relevance_score("Нужен антивирус для почты", "Антивирус защитит почту") >= 0.8
    assert 0.5 <= relevance_score("защитить почту и файлы сотрудников", "защита почты для сотрудников") < 0.8
    assert relevance_score("Нужен антивирус для почты", "Лицензия на бухгалтерию") < 0.5
    assert relevance_score("и что", "любой ответ") == 0