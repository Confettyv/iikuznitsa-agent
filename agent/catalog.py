import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STOP = {
    "нужен",
    "нужна",
    "нужно",
    "нужны",
    "хочу",
    "хотим",
    "купить",
    "сколько",
    "стоит",
    "цена",
    "цену",
    "стоимость",
    "для",
    "на",
    "и",
    "в",
    "с",
    "по",
    "или",
    "а",
    "есть",
    "ли",
    "мне",
    "нам",
    "лицензия",
    "лицензии",
    "лицензию",
    "программа",
    "подскажите",
    "пожалуйста",
    "добрый",
    "день",
    "здравствуйте",
    "какая",
    "какой",
    "какие",
    "the",
    "for",
}
PACK_KEYS = ("К-во пользователей до", "К-во узлов")
NOT_NEW = (
    "академ",
    "продлен",
    "образоват",
    "учебн",
    "миграц",
    "cross-grade",
    "upgrade",
    "обновлен",
)
COLUMNS = (
    "o.id, o.grp, o.available, o.name, o.vendor, o.url, o.price, o.cat, c.path, o.params, "
    "o.registry, o.domestic"
)


@dataclass(frozen=True)
class Offer:
    id: int
    grp: int
    available: bool
    name: str
    vendor: str
    url: str
    price: float
    cat: int
    path: str
    params: dict[str, str] = field(hash=False)
    registry: str
    domestic: str

    @property
    def priced(self) -> bool:
        return self.available and self.price > 0

    @property
    def fresh(self) -> bool:
        return not any(w in self.name.lower() for w in NOT_NEW)

    @property
    def pack(self) -> int | None:
        for key in PACK_KEYS:
            value = self.params.get(key, "")
            if value.isdigit() and re.search(rf"(?<!\d){value}(?!\d)", self.name):
                return int(value)
        return None

    def packs(self, need: int) -> int:
        return -(-need // self.pack) if self.pack else need

    def fits(self, need: int) -> bool:
        return self.pack is not None or not any(k in self.params for k in PACK_KEYS)

    def card(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "price": self.price if self.priced else None,
            "available": self.available,
            "url": self.url,
            "domestic": self.domestic or None,
            "params": self.params,
        }


@dataclass(frozen=True)
class Group:
    grp: int
    offers: tuple[Offer, ...]

    @property
    def title(self) -> str:
        return self.offers[0].name.split(" (")[0]

    def axes(self) -> dict[str, list[str]]:
        values: dict[str, set[str]] = {}
        for offer in self.offers:
            for key, value in offer.params.items():
                values.setdefault(key, set()).add(value)
        missing = {k for k in values if any(k not in o.params for o in self.offers)}
        return {k: sorted(v, key=sort_key) for k, v in values.items() if len(v) > 1 or k in missing}

    def narrow(self, chosen: dict[str, str]) -> "Group":
        offers = list(self.offers)
        for key, want in chosen.items():
            offers = pick(offers, key, want) or offers
        return Group(self.grp, tuple(offers))

    def summary(self) -> dict[str, Any]:
        prices = [o.price for o in self.offers if o.priced]
        cheapest = min(self.offers, key=lambda o: (not o.priced, o.price))
        return {
            "group": self.grp,
            "offer": cheapest.id,
            "title": self.title,
            "vendor": self.offers[0].vendor,
            "category": self.offers[0].path,
            "variants": len(self.offers),
            "price_from": min(prices) if prices else None,
            "price_to": max(prices) if prices else None,
            "domestic": next((o.domestic for o in self.offers if o.domestic), None),
            "axes": {k: v[:12] for k, v in self.axes().items()},
        }


def sort_key(value: str) -> tuple[float, str]:
    number = re.match(r"\d+", value)
    return (float(number.group()) if number else float("inf"), value)


def pick(offers: list[Offer], key: str, want: str) -> list[Offer]:
    want_l = want.lower().strip()
    exact = [o for o in offers if o.params.get(key, "").lower() == want_l]
    if exact:
        return exact
    if want_l.isdigit():
        numeric = [
            (int(m.group()), o)
            for o in offers
            if (m := re.match(r"\d+", o.params.get(key, ""))) and int(m.group()) >= int(want_l)
        ]
        if numeric:
            least = min(n for n, _ in numeric)
            return [o for n, o in numeric if n == least]
    return [o for o in offers if want_l in o.params.get(key, "").lower()]


def coverage(wanted: list[str], name: str) -> int:
    have = re.findall(r"\w+", name.lower())
    return sum(
        any(h == w or (not w.isdigit() and h.startswith(stem(w)[1:-2])) for h in have)
        for w in wanted
    )


def stem(word: str) -> str:
    if re.fullmatch(r"[а-яё]+", word) and len(word) >= 5:
        word = word[: -2 if len(word) > 6 else -1]
    return f'"{word}"*'


def fts_query(text: str, joiner: str, column: str = "") -> str:
    words = [
        w
        for w in re.findall(r"\w+", text.lower())
        if w not in STOP
        and (len(w) > 1 or w.isdigit())
        and (column or not w.isdigit() or len(w) > 3)
    ]
    return f" {joiner} ".join(column + stem(w) for w in words)


class Catalog:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)

    def _offers(self, where: str, args: tuple[Any, ...]) -> list[Offer]:
        rows = self.db.execute(
            f"select {COLUMNS} from offers o left join categories c on c.id = o.cat where {where}",
            args,
        ).fetchall()
        return [
            Offer(
                r[0],
                r[1],
                bool(r[2]),
                r[3],
                r[4],
                r[5],
                r[6],
                r[7],
                r[8] or "",
                json.loads(r[9]),
                r[10],
                r[11],
            )
            for r in rows
        ]

    def search(self, text: str, limit: int = 5, domestic: bool = False) -> list[Group]:
        for joiner, column in (("AND", "name : "), ("AND", ""), ("OR", "")):
            query = fts_query(text, joiner, column)
            if not query:
                return []
            rows = self.db.execute(
                "select o.id, o.grp, o.name from offers_fts f join offers o on o.id = f.rowid "
                "where offers_fts match ? and (? = 0 or o.domestic != '') "
                "order by bm25(offers_fts, 10, 6, 3, 1) limit 300",
                (query, int(domestic)),
            ).fetchall()
            if rows:
                break
        wanted = [w for w in re.findall(r"\w+", text.lower()) if w not in STOP]
        rows.sort(key=lambda r: -coverage(wanted, r[2]))
        groups: list[int] = []
        for oid, grp, _ in rows:
            key = grp or -oid
            if key not in groups:
                groups.append(key)
            if len(groups) == limit:
                break
        return [self.group(key) for key in groups]

    def group(self, key: int) -> Group:
        if key < 0:
            return Group(key, tuple(self._offers("o.id = ?", (-key,))))
        return Group(key, tuple(self._offers("o.grp = ? order by o.price", (key,))))

    def offer(self, oid: int) -> Offer | None:
        found = self._offers("o.id = ?", (oid,))
        return found[0] if found else None

    def categories(self, text: str, limit: int = 8) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "select c.id, c.path, (select count(*) from offers o where o.available = 1 and "
            "(o.cat = c.id or o.cat in (select id from categories where parent = c.id))) n "
            "from (select rowid, bm25(categories_fts) r from categories_fts "
            "where categories_fts match ? order by r limit 60) f "
            "join categories c on c.id = f.rowid where n > 0 order by f.r limit ?",
            (fts_query(text, "OR"), limit),
        ).fetchall()
        return [{"category": r[0], "path": r[1], "offers": r[2]} for r in rows]

    def in_category(self, cat: int, domestic: bool = False, limit: int = 5) -> list[Group]:
        rows = self.db.execute(
            "select case when grp = 0 then -id else grp end k, count(*) n from offers "
            "where (cat = ? or cat in (select id from categories where parent = ?)) "
            "and available = 1 and price > 0 and (? = 0 or domestic != '') "
            "group by k order by n desc limit ?",
            (cat, cat, int(domestic), limit),
        ).fetchall()
        return [self.group(r[0]) for r in rows]

    def analogs(self, offer: Offer, limit: int = 3) -> list[Group]:
        found = self.in_category(offer.cat, domestic=True, limit=limit)
        root = offer.path.split(" / ")[0]
        leaf = offer.path.split(" / ")[-1]
        cats = [
            r[0]
            for r in self.db.execute(
                "select id from categories where path like ? and path like '%Импортозамещ%' "
                "and parent in (select id from categories where parent = 0)",
                (f"{root} /%",),
            )
        ] + [c["category"] for c in self.categories(leaf, 5)]
        for cat in cats:
            if len(found) >= limit:
                break
            found += [
                g
                for g in self.in_category(cat, domestic=True, limit=limit)
                if g.grp not in {f.grp for f in found}
            ]
        fresh = [
            Group(g.grp, kept)
            for g in found
            if g.grp != offer.grp
            and (kept := tuple(o for o in g.offers if o.fresh))
        ]
        return fresh[:limit]
