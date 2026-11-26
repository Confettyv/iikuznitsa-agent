from pathlib import Path

from agent.scenarios import check, real_sample

OUT = {
    "error": None,
    "steps": [{"tool": "search_products"}],
    "messages": [{"kind": "question", "text": "Какой срок? Сколько пользователей?"}],
    "offers": [],
    "quote": None,
}


def test_check_names_each_miss() -> None:
    expect = {"tools": ["search_products", "russian_analogs"], "offers": True, "max_questions": 1}
    assert check(expect, OUT) == ["не вызван russian_analogs", "нет карточек", "вопросов больше 1"]
    assert check({"tools": ["search_products"], "kinds": ["question"]}, OUT) == []
    assert check({"quote_max": 300000}, {**OUT, "quote": {"total": 4040920}}) == [
        "КП дороже 300000"
    ]


def test_real_sample_reads_chat_lines(tmp_path: Path) -> None:
    lines = [f"#{i} [Госзакупки / процедуры] [store.softline.ru/x/] вопрос {i}" for i in range(5)]
    lines += [f"#{i} [Просто цена конкретного товара] [] цена {i}" for i in range(10, 18)]
    lines += [
        f"#{i} [{c}] [] текст"
        for i, c in enumerate(
            ["Прочее (покупка)"] * 7
            + ["Счет / КП как документ (с реквизитами)"] * 4
            + ["Доступность вендора (можно ли купить)"] * 3
            + ["Физлицо / самозанятый / срок"] * 3,
            start=100,
        )
    ]
    (tmp_path / "a.txt").write_text("\n\n".join(lines), encoding="utf-8")
    cases = real_sample(tmp_path)
    gov = [c for c in cases if "Госзакупки" in c["name"]]
    assert len(cases) == 30 and len(gov) == 5
    assert gov[0]["page"] == "store.softline.ru/x/"
    assert gov[0]["turns"][0]["expect"] == {"kinds": ["handoff"]}
