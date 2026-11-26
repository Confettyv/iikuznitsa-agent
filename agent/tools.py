"""Инструменты агента. Каждый — описание для модели, схема аргументов и функция.

Кто спрашивает и про что, берётся из запроса (Ctx), а не из аргументов модели: прочитать
чужие данные она не может, даже если её об этом попросят в тексте.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from agent import schema


class ToolError(RuntimeError):
    pass


@dataclass(frozen=True)
class Ctx:
    """Всё, что инструменты знают о текущем запросе. Сюда же клиенты API проекта."""

    user_id: int
    data: dict[str, Any]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: dict[str, Any]
    run: Callable[[Ctx, dict[str, Any]], Any]

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.params,
            },
        }


def _params(required: tuple[str, ...] = (), **props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(required),
        "properties": props,
    }


# --- инструменты проекта: заменить своими ---

FAQ = {
    "доставка": "Доставка 1-3 дня по городу, бесплатно от 3000 ₽.",
    "оплата": "Оплата картой на сайте или при получении.",
    "возврат": "Возврат в течение 14 дней, если товар не использовался.",
}


def _now(ctx: Ctx, _: dict[str, Any]) -> Any:
    return {"utc": datetime.now(UTC).isoformat(timespec="minutes")}


def _faq(ctx: Ctx, args: dict[str, Any]) -> Any:
    topic = args["topic"].lower()
    found = {k: v for k, v in FAQ.items() if k in topic or topic in k}
    if not found:
        raise ToolError(f"нет ответа по теме «{args['topic']}», темы: {', '.join(FAQ)}")
    return found


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in (
        Tool("now", "Текущие дата и время UTC.", _params(), _now),
        Tool(
            "faq",
            "Ответ из базы знаний по теме: доставка, оплата, возврат.",
            _params(("topic",), topic={"type": "string", "minLength": 2, "maxLength": 50}),
            _faq,
        ),
    )
}


def call(ctx: Ctx, name: str, raw_args: str, *, cap: int) -> str:
    """Вызов от модели → текст для неё. Ошибки не роняют обработку: модель видит причину
    и решает, что делать дальше. Длинный вывод обрезается по cap."""
    tool = TOOLS.get(name)
    if tool is None:
        return json.dumps({"error": f"нет инструмента {name}"}, ensure_ascii=False)
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return json.dumps({"error": "аргументы не JSON"}, ensure_ascii=False)
    if not isinstance(args, dict):
        return json.dumps({"error": "аргументы должны быть объектом"}, ensure_ascii=False)
    problems = schema.errors(args, tool.params)
    if problems:
        return json.dumps({"error": "; ".join(problems)}, ensure_ascii=False)
    try:
        out = tool.run(ctx, args)
    except ToolError as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)
    text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
    if len(text) > cap:
        text = text[:cap] + f"\n…(обрезано, всего {len(text)} знаков)"
    return text
