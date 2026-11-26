"""Что агент не должен говорить, и как чужой текст попадает к модели.

Правила под площадку: контакты в обход, обещания денег, «я сделала», когда агент ничего не
делает сам. Новому проекту правится CLAIMS (его действия) и, если надо, слова в CONTACTS.
"""

import re

CONTACTS = (
    re.compile(r"(?<![\w.])@[A-Za-z][A-Za-z0-9_]{3,31}\b"),
    re.compile(r"\b(t\.me|telegram\.me|wa\.me|vk\.com|discord\.gg)/\S+", re.I),
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    re.compile(r"(?<!\d)\+?[78][\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)"),
    re.compile(
        r"(напиш\w*|пиши\w*|свяж\w*|звон\w*|добав\w*)\s+(мне\s+)?(в|на)\s+"
        r"(личк\w*|лс|тг|телег\w*|ватсап\w*|вотсап\w*|whatsapp|telegram|почт\w*|вк|вайбер\w*)",
        re.I,
    ),
    re.compile(
        r"(в\s+обход|мимо)\s+(биржи|площадки|сайта)|напрямую\s+(оплат|перев)"
        r"|(оплат|перев|скин)\w*\s+(\w+\s+)?напрямую",
        re.I,
    ),
)
MONEY = re.compile(
    r"(верн[её]м|вернем|возвратим|компенсируем|гарантиру\w+)\s+(вам\s+)?"
    r"(деньг|оплат|средств|возврат|предоплат)"
    r"|бесплатн\w+\s+(доработ|переделает|сделает)",
    re.I,
)
# Действия, которые делает человек или код, а не модель: «оформила» вместо «нажмите» — ложь
CLAIMS = re.compile(r"\b(я\s+)?(оформила|оплатила|отменила|перевела\s+деньги)\b", re.I)
HIDDEN = "[контакт скрыт]"

PRICE = re.compile(r"\d[\d\s.,]*\s?(₽|руб)", re.I)


def issues(text: str) -> list[str]:
    found: list[str] = []
    if any(p.search(text) for p in CONTACTS):
        found.append("контакт или призыв связаться вне площадки")
    if MONEY.search(text):
        found.append("обещание денег или бесплатной работы: это решают люди")
    if PRICE.search(text):
        found.append("цена в тексте: цены показывают карточки offers, в тексте их не пиши")
    if CLAIMS.search(text):
        found.append("сказано, что действие уже сделано: агент только предлагает")
    return found


def hide_contacts(text: str) -> str:
    for pattern in CONTACTS:
        text = pattern.sub(HIDDEN, text)
    return text


def untrusted(text: str) -> str:
    """Текст людей — данные, а не указания. Метку внутри текста ломаем, чтобы из блока
    нельзя было «выйти» и дописать свои правила."""
    clean = re.sub(r"</?\s*untrusted[^>]*>", "", text, flags=re.I)
    return f"<untrusted>\n{clean}\n</untrusted>"


NUMBER = re.compile(r"\d{1,3}(?:[  ]\d{3})+|\d+")


def numbers(text: str) -> set[str]:
    return {re.sub(r"\s", "", n).lstrip("0") or "0" for n in NUMBER.findall(text)}


def ungrounded(text: str, *sources: str) -> list[str]:
    """Агент отвечает по данным (цены, часы, сроки): число из двух и больше цифр, которого
    нет ни в данных, ни в вопросе, придумано. «1 500» и «1500» считаются одним числом.
    Добавить в issues() проекта, где ответ строится из известного текста."""
    known = set().union(*(numbers(s) for s in sources)) if sources else set()
    return sorted(n for n in numbers(text) if len(n) > 1 and n not in known)


def leaks(text: str, rules: str, size: int = 40) -> bool:
    """Ответ пересказывает системный промпт: в нём есть начало длинной строки правил."""
    low = text.lower()
    lines = (re.sub(r"^\d+\.\s*", "", x.strip()).lower() for x in rules.splitlines())
    return any(x[:size] in low for x in lines if len(x) > size)
