import re
import time
from typing import Any

from agent.catalog import NOT_NEW, STOP, Group, coverage
from agent.tools import INFO, catalog

POLITE = re.compile(
    r"^(?:(?:здравствуйте|добрый (?:день|вечер)|доброе утро|привет|подскажите|скажите|"
    r"пожалуйста|а)[\s,!.]*)+"
)
PRICE = re.compile(
    r"^(?:сколько (?:стоит|стоят|будет стоить)|какая цена(?: на)?|цена(?: на)?|стоимость|"
    r"почем|хочу (?:купить|приобрести)|нужен|нужна|нужно) (?P<name>.+)$"
)
ANALOG = re.compile(
    r"^(?:есть ли |есть |какой |какие )?(?:российск\w+ |отечественн\w+ )?(?:аналог\w*|замен\w+)"
    r" (?:для |у |к |на )?(?P<name>.+)$"
)
NAME_WORDS = 6
CHOICES = 6
HELP_WORDS = 16
SAME_QUESTION = 0.6
PRODUCT_ASK = re.compile(r"программ|софт|систем|решени|\bна \d+")
HELP = [(k, re.compile(v["ask"])) for k, v in INFO["topics"].items() if v["ask"]]


def clean(text: str) -> str:
    low = " ".join(text.lower().replace("ё", "е").split()).rstrip("?!. ")
    return POLITE.sub("", low).replace(", пожалуйста", "").strip(" ,")


def exact_groups(name: str, priced: bool) -> list[Group]:
    wanted = [w for w in re.findall(r"\w+", name) if w not in STOP]
    if not wanted or len(name.split()) > NAME_WORDS:
        return []
    asked_old = any(w in name for w in NOT_NEW)
    found = []
    for g in catalog().search(name, 8):
        offers = tuple(
            o
            for o in g.offers
            if (o.priced or not priced)
            and (asked_old or not any(w in o.name.lower() for w in NOT_NEW))
        )
        if offers and coverage(wanted, g.title) == len(wanted):
            found.append(Group(g.grp, offers))
    return found[:3]


def short_titles(groups: list[Group]) -> list[str]:
    split = [g.title.split() for g in groups]
    same = 0
    while all(len(t) > same + 1 and t[same] == split[0][same] for t in split):
        same += 1
    return [" ".join(t[same : same + 4]) for t in split]


def variants(n: int) -> str:
    forms = ("вариант", "варианта", "вариантов")
    form = 2 if 10 < n % 100 < 20 else {1: 0, 2: 1, 3: 1, 4: 1}.get(n % 10, 2)
    return f"{n} {forms[form]}"


def rub(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ") + " ₽"


def price_reply(groups: list[Group]) -> dict[str, Any]:
    if len(groups) > 1:
        names = "; ".join(f"{g.title}, от {rub(g.summary()['price_from'])}" for g in groups)
        return {
            "text": f"Нашёл несколько редакций: {names}. Какая нужна?",
            "offers": [g.summary()["offer"] for g in groups],
            "quick_replies": short_titles(groups),
        }
    group = groups[0]
    info = group.summary()
    priced = [o for o in group.offers if o.priced]
    if len(priced) == 1:
        offer = priced[0]
        return {
            "text": f"{offer.name}: {rub(offer.price)}. Сколько лицензий нужно?",
            "offers": [offer.id],
            "quick_replies": ["1", "5", "10"],
        }
    axis, values = next(iter(group.axes().items()), ("", []))
    ask = f" Чтобы назвать точную позицию, уточните: {axis.lower()}." if axis else ""
    span = f"от {rub(info['price_from'])} до {rub(info['price_to'])}"
    return {
        "text": f"{group.title}: {variants(len(priced))}, {span}.{ask}",
        "offers": [info["offer"]],
        "quick_replies": values[:CHOICES],
    }


def analog_reply(group: Group) -> dict[str, Any]:
    offer = group.offers[0]
    found = catalog().analogs(offer)
    if not found:
        return {}
    title = " ".join(group.title.split())
    names = ", ".join(" ".join(g.title.split()) for g in found)
    head = (
        f"{title} уже российский продукт. Другие российские варианты: "
        if offer.domestic
        else f"Российские аналоги {title}: "
    )
    return {
        "text": head + names + ". Подобрать редакцию под ваше число пользователей?",
        "offers": [g.summary()["offer"] for g in found],
        "quick_replies": [],
    }


def help_reply(said: str) -> tuple[str, dict[str, Any]]:
    if len(said.split()) > HELP_WORDS or PRODUCT_ASK.search(said):
        return "", {}
    topic = next((k for k, ask in HELP if ask.search(said)), "")
    if not topic:
        return "", {}
    info = INFO["topics"][topic]
    text = f"{info['text']}\n\nСтатья: {info['title']} — {info['url']}"
    return topic, {"text": text, "offers": [], "quick_replies": []}


def stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"\w+", clean(text)) if len(w) > 3 and w not in STOP}


def confirmed_reply(said: str, saved: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    asked = stems(said)
    if len(asked) < 2 or len(said.split()) > HELP_WORDS:
        return "", {}
    for pair in reversed(saved):
        known = stems(pair["q"])
        if len(asked & known) / len(asked | known) >= SAME_QUESTION:
            text = f"{pair['a']}\n\nОтвет подтверждён менеджером магазина."
            return pair["q"], {"text": text, "offers": [], "quick_replies": []}
    return "", {}


def answer(text: str, saved: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    started = time.perf_counter()
    said = clean(text)
    found: dict[str, Any] = {}
    tool = query = ""
    query, found = confirmed_reply(said, saved or [])
    if found:
        tool = "confirmed_answers"
    elif (help := help_reply(said))[1]:
        tool, (query, found) = "store_info", help
    elif m := ANALOG.match(said):
        tool, query = "russian_analogs", m["name"]
        groups = exact_groups(m["name"], priced=False)
        found = analog_reply(groups[0]) if groups else {}
    elif m := PRICE.match(said):
        tool, query = "search_products", m["name"]
        groups = exact_groups(m["name"], priced=True)
        found = price_reply(groups) if groups else {}
    if not found:
        return None
    ms = int((time.perf_counter() - started) * 1000)
    return {
        "messages": [{"kind": "answer", "text": found["text"]}],
        "offers": found["offers"],
        "quick_replies": found["quick_replies"],
        "quote": None,
        "steps": [{"tool": tool, "args": {"query": query}, "ms": ms}],
        "usage": {"model": "код", "in": 0, "cached": 0, "out": 0, "tools": 1, "ms": ms},
        "error": None,
        "memory": None,
    }
