"""Поддельный режим (AGENT_FAKE=1): модель не вызывается, ответ берётся из
skills/fake/<навык>.json. Он идёт через ту же проверку и фильтр, что и живой, поэтому
интерфейс и интеграцию можно делать и тестировать без токенов."""

import json
from typing import Any

from agent.skills import SKILLS


def respond(skill_id: str) -> dict[str, Any]:
    path = SKILLS / "fake" / f"{skill_id}.json"
    if path.exists():
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data
    return {"messages": [{"kind": "answer", "text": f"[тест] ответ навыка {skill_id}"}]}
