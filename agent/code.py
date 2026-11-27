"""Навыки без модели (`model: "code"` в реестре): ответ собирает код из фактов, 0 токенов.
Ответ того же вида, что у модели, и проходит ту же проверку схемой и фильтр в core.
Подходит, где решение — сортировка, подсчёт или шаблон: модель там только тратит бюджет."""

import json
import re
from collections.abc import Callable
from typing import Any

from agent import skills


def smalltalk(req: Any) -> dict[str, Any]:
    said = skills.words(req.text)
    groups = skills.whole_groups("smalltalk.json")
    found = (t for phrases, t in groups if any(re.search(rf"\b{p}\b", said) for p in phrases))
    text = next(found, groups[-1][1])
    if req.data.get("language") == "en":
        raw = json.loads((skills.SKILLS / "smalltalk.json").read_text(encoding="utf-8"))
        for group in raw:
            if any(re.search(rf"\b{re.escape(skills.words(phrase))}\b", said)
                   for phrase in group["phrases"]):
                text = group.get("text_en", text)
                break
    return {"messages": [{"kind": "answer", "text": text}]}


# навык → функция(запрос) → ответ по skills/schemas/output.json; ошибка инструмента — Stop
HANDLERS: dict[str, Callable[[Any], dict[str, Any]]] = {"smalltalk": smalltalk}
