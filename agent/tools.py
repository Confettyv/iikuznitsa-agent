"""Инструменты агента. Каждый — описание для модели, схема аргументов и функция.

Кто спрашивает и про что, берётся из запроса (Ctx), а не из аргументов модели: прочитать
чужие данные она не может, даже если её об этом попросят в тексте.
"""

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from agent import config, schema
from agent.catalog import NOT_NEW, Catalog


class ToolError(RuntimeError):
    pass


@dataclass(frozen=True)
class Ctx:
    """Всё, что инструменты знают о текущем запросе. Сюда же клиенты API проекта."""

    user_id: int
    data: dict[str, Any]
    trace: list[dict[str, Any]] = field(default_factory=list)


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


# --- инструменты магазина: цены и состав только из фида, вопросы считает код ---

ROOT = Path(__file__).resolve().parent.parent
INFO = json.loads((ROOT / "skills" / "store_info.json").read_text(encoding="utf-8"))


@cache
def catalog() -> Catalog:
    return Catalog(ROOT / config.load().catalog_db)


def _search(ctx: Ctx, args: dict[str, Any]) -> Any:
    groups = catalog().search(args["query"], 5, bool(args.get("domestic")))
    if not groups:
        raise ToolError("ничего не найдено: переформулируй запрос или поищи категорию")
    return [g.summary() for g in groups]


def _variants(ctx: Ctx, args: dict[str, Any]) -> Any:
    group = catalog().group(args["group"])
    if not group.offers:
        raise ToolError("нет такой группы")
    chosen = dict(args.get("chosen") or {})
    axes = group.axes()
    # Translate common customer phrasing to the catalog's exact values. A miss
    # in Group.narrow deliberately keeps the whole group, so normalize first.
    for key, requested in list(chosen.items()):
        values = axes.get(key, [])
        normalized = requested.strip().lower()
        if key == "Тип лицензии" and any(w in normalized for w in ("нов", "new", "full")):
            match = next(
                (v for v in values if v.lower() in ("полная версия", "новая лицензия")),
                None,
            )
            if match:
                chosen[key] = match
        elif key == "Срок действия":
            years = re.search(r"(\d+)\s*(?:года|год|лет|years?|yrs?)", normalized)
            if years:
                months = int(years.group(1)) * 12
                match = next(
                    (
                        v
                        for v in values
                        if re.search(rf"\b{months}\s*(?:мес|месяц|months?)", v.lower())
                    ),
                    None,
                )
                if match:
                    chosen[key] = match
    narrowed = group.narrow(chosen)
    axes = narrowed.axes()
    return {
        "title": group.title,
        "variants_left": len(narrowed.offers),
        "ask_about": {k: v[:12] for k, v in axes.items()},
        "offers": [o.card() for o in narrowed.offers[:5]],
    }


def _categories(ctx: Ctx, args: dict[str, Any]) -> Any:
    found = catalog().categories(args["query"])
    if not found:
        raise ToolError("категории не найдены: попробуй другие слова")
    return found


def _in_category(ctx: Ctx, args: dict[str, Any]) -> Any:
    users, budget = args.get("users"), args.get("budget")
    groups = catalog().in_category(args["category"], bool(args.get("domestic")), 20 if users else 5)
    if not users:
        return [g.summary() for g in groups]
    found = []
    for g in groups:
        fits = sorted(
            (o.price * o.packs(users), o.id, o.name)
            for o in g.offers
            if o.priced and o.fits(users) and not any(w in o.name.lower() for w in NOT_NEW)
        )
        fits = [f for f in fits if not budget or f[0] <= budget]
        if fits:
            total, oid, name = fits[0]
            found.append({**g.summary(), "fit": {"offer": oid, "name": name, "total": total}})
    return found[:5] or "в категории нет новых лицензий под это число пользователей и бюджет"


def _analogs(ctx: Ctx, args: dict[str, Any]) -> Any:
    offer = catalog().offer(args["offer_id"])
    if offer is None:
        raise ToolError("нет такого товара")
    return {
        "product": offer.name,
        "product_is_russian": offer.domestic or False,
        "analogs": [g.summary() for g in catalog().analogs(offer)] or "в каталоге нет",
    }


def _info(ctx: Ctx, args: dict[str, Any]) -> Any:
    stems = {w[:4] for w in re.findall(r"\w+", args["topic"].lower()) if len(w) > 3}
    found = {k: v for k, v in INFO["topics"].items() if stems & {w[:4] for w in k.split()}}
    if not found:
        raise ToolError("нет такой темы, темы: " + ", ".join(INFO["topics"]))
    return {"source": INFO["source"], **found}


INT = {"type": "integer"}
QUERY = {"type": "string", "minLength": 2, "maxLength": 120}
FLAG = {"type": "boolean"}

TOOLS: dict[str, Tool] = {
    t.name: t
    for t in (
        Tool(
            "search_products",
            "Поиск продукта по названию или словам. Возвращает группы: название, вендор, "
            "категория, число вариантов, цены от-до, признак российского ПО и оси, по которым "
            "варианты различаются. domestic=true ищет только российское ПО.",
            _params(("query",), query=QUERY, domestic=FLAG),
            _search,
        ),
        Tool(
            "product_variants",
            "Сузить группу по ответам клиента. chosen: {ось: значение} из ask_about; для "
            "количества пользователей или узлов передай число. Возвращает оставшиеся оси "
            "(о них и спрашивать) и до 5 вариантов с ценой.",
            _params(
                ("group",),
                group=INT,
                chosen={"type": "object", "additionalProperties": {"type": "string"}},
            ),
            _variants,
        ),
        Tool(
            "find_categories",
            "Категории каталога по задаче клиента (например «резервное копирование», "
            "«антивирус для организаций», «почтовый сервер»).",
            _params(("query",), query=QUERY),
            _categories,
        ),
        Tool(
            "category_products",
            "Ходовые продукты категории, доступные к заказу. С users (и budget в ₽) — только новые "
            "лицензии, закрывающие столько пользователей в бюджете; fit — лучшая позиция и итог.",
            _params(("category",), category=INT, domestic=FLAG, users=INT, budget=INT),
            _in_category,
        ),
        Tool(
            "russian_analogs",
            "Российские аналоги товара из каталога с основанием (реестр, раздел, производитель).",
            _params(("offer_id",), offer_id=INT),
            _analogs,
        ),
        Tool(
            "store_info",
            "Правила магазина: оформление заказа, юрлицо счет документы, физлицо оплата, "
            "доставка сроки, скидки, предзаказ, статус заказа, госзакупки тендер, "
            "лицензирование консультация.",
            _params(("topic",), topic=QUERY),
            _info,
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
    started = time.perf_counter()
    try:
        out = tool.run(ctx, args)
    except ToolError as e:
        out = {"error": str(e)}
    ms = round((time.perf_counter() - started) * 1000)
    ctx.trace.append({"tool": name, "args": args, "ms": ms})
    text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
    if len(text) > cap:
        text = text[:cap] + f"\n…(обрезано, всего {len(text)} знаков)"
    return text
