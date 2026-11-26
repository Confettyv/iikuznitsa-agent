import json
import re
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

EMPTY = {"", "другое или отсутствует", "не определено"}
REGISTRY = "Номер записи в реестре отечественного ПО"
RU_LATIN = {"PRO32", "Postgres Professional", "Positive Technologies", "BaseALT", "Яндекс"}

SCHEMA = """
create table categories (id integer primary key, parent integer, name text, path text);
create table offers (
  id integer primary key, grp integer, available integer, name text, vendor text, url text,
  price real, cat integer, descr text, params text, registry text, domestic text
);
create virtual table offers_fts using fts5(
  name, vendor, path, descr, tokenize = 'unicode61 remove_diacritics 2'
);
create virtual table categories_fts using fts5(path, tokenize = 'unicode61 remove_diacritics 2');
"""


def text(el: ET.Element, tag: str) -> str:
    return (el.findtext(tag) or "").strip()


def offer_row(el: ET.Element) -> tuple[object, ...]:
    params: dict[str, list[str]] = {}
    for p in el.iter("param"):
        value = (p.text or "").strip()
        if value.lower() not in EMPTY:
            params.setdefault(p.get("name", ""), []).append(value)
    joined = {k: "; ".join(v) for k, v in params.items()}
    return (
        int(el.get("id", "0")),
        int(el.get("group_id") or text(el, "group_id") or 0),
        1 if el.get("available") == "true" else 0,
        text(el, "name"),
        text(el, "vendor"),
        text(el, "url"),
        float(text(el, "price") or 0),
        int(text(el, "categoryId") or 0),
        text(el, "description"),
        json.dumps(joined, ensure_ascii=False),
        joined.get(REGISTRY, ""),
        "",
    )


def domestic(registry: str, vendor: str, path: str) -> str:
    if registry:
        return f"реестр отечественного ПО № {registry}"
    if "Импортозамещение" in path or "Российск" in path:
        return "раздел каталога «Импортозамещение»"
    cyrillic_only = re.search("[а-яА-ЯёЁ]", vendor) and not re.search("[A-Za-z]{3}", vendor)
    if cyrillic_only or vendor in RU_LATIN:
        return "российский производитель"
    return ""


def build(feed: Path, db_path: Path) -> int:
    tmp = db_path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(SCHEMA)
    cats: dict[int, tuple[int, str]] = {}
    batch: list[tuple[object, ...]] = []
    count = 0
    for _, el in ET.iterparse(feed, events=("end",)):
        if el.tag == "category":
            cats[int(el.get("id", "0"))] = (int(el.get("parentId") or 0), (el.text or "").strip())
        elif el.tag == "offer":
            batch.append(offer_row(el))
            el.clear()
            if len(batch) == 5000:
                db.executemany("insert into offers values (?,?,?,?,?,?,?,?,?,?,?,?)", batch)
                count += len(batch)
                batch.clear()
    db.executemany("insert into offers values (?,?,?,?,?,?,?,?,?,?,?,?)", batch)
    count += len(batch)

    def path(cid: int) -> str:
        names: list[str] = []
        while cid in cats and len(names) < 10:
            parent, name = cats[cid]
            names.append(name)
            cid = parent
        return " / ".join(reversed(names))

    paths = {cid: path(cid) for cid in cats}
    db.executemany(
        "insert into categories values (?,?,?,?)",
        [(cid, parent, name, paths[cid]) for cid, (parent, name) in cats.items()],
    )
    db.executemany(
        "insert into categories_fts(rowid, path) values (?,?)", list(paths.items())
    )
    rows = db.execute("select id, name, vendor, cat, descr from offers").fetchall()
    db.executemany(
        "insert into offers_fts(rowid, name, vendor, path, descr) values (?,?,?,?,?)",
        [(i, n, v, paths.get(c, ""), d) for i, n, v, c, d in rows],
    )
    db.executemany(
        "update offers set domestic = ? where id = ?",
        [
            (basis, i)
            for i, reg, vendor, c in db.execute("select id, registry, vendor, cat from offers")
            if (basis := domestic(reg, vendor, paths.get(c, "")))
        ],
    )
    db.execute("create index offers_grp on offers(grp)")
    db.execute("create index offers_cat on offers(cat)")
    db.commit()
    db.execute("vacuum")
    db.close()
    tmp.replace(db_path)
    return count


if __name__ == "__main__":
    started = time.monotonic()
    feed, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    n = build(feed, out)
    print(f"{n} offers in {time.monotonic() - started:.0f} s, {out.stat().st_size >> 20} MB")
