"""Навыки: что агент умеет. Всё в skills/registry.json и .md рядом — поправить навык можно
без кода, перед выкладкой он проходит свои образцы (skills/evals).

Выбор: сначала тип запроса (kind), фразы только уточняют выбор между подходящими навыками.
Модель не угадывает навык: это делает код, бесплатно и предсказуемо.
"""

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

SKILLS = Path(__file__).resolve().parent.parent / "skills"
ALLOWED = re.compile(r"[a-zа-я\s.,!?;:()…—–]*")
PUNCTUATION = re.compile(r"[.,!?;:()…—–]")


def words(text: str) -> str:
    low = text.lower().replace("ё", "е")
    return " ".join(PUNCTUATION.sub(" ", low).split()) if ALLOWED.fullmatch(low) else ""


@cache
def whole_groups(instructions: str) -> tuple[tuple[tuple[str, ...], str], ...]:
    raw = json.loads((SKILLS / instructions).read_text(encoding="utf-8"))
    return tuple((tuple(words(p) for p in g["phrases"]), g["text"]) for g in raw)


def whole_match(text: str, phrases: tuple[str, ...]) -> bool:
    one = "|".join(sorted(map(re.escape, phrases), key=len, reverse=True))
    said = words(text)
    return bool(said) and re.fullmatch(rf"(?:{one})(?: (?:{one}))*", said) is not None


@dataclass(frozen=True)
class Skill:
    id: str
    kinds: tuple[str, ...]
    instructions: str
    tools: tuple[str, ...]
    model: str
    max_rounds: int
    match_phrases: tuple[str, ...] = ()
    default: bool = False
    draft_model: str = ""
    whole: bool = False

    def hits(self, text: str) -> int:
        if self.whole:
            phrases = tuple(p for group, _ in whole_groups(self.instructions) for p in group)
            return 100 if whole_match(text, phrases) else 0
        low = text.lower()
        return sum(1 for phrase in self.match_phrases if phrase in low)

    def prompt(self) -> str:
        return (SKILLS / self.instructions).read_text(encoding="utf-8")


def _skill(raw: dict[str, Any]) -> Skill:
    return Skill(
        id=raw["id"],
        kinds=tuple(raw["kinds"]),
        instructions=raw["instructions"],
        tools=tuple(raw.get("tools", ())),
        model=raw["model"],
        max_rounds=int(raw["max_rounds"]),
        match_phrases=tuple(raw.get("match_phrases", ())),
        default=bool(raw.get("default", False)),
        draft_model=str(raw.get("draft_model", "")),
        whole=bool(raw.get("whole", False)),
    )


@cache
def registry() -> tuple[Skill, ...]:
    raw = json.loads((SKILLS / "registry.json").read_text(encoding="utf-8"))
    return tuple(_skill(item) for item in raw)


def find(skill_id: str) -> Skill | None:
    return next((s for s in registry() if s.id == skill_id), None)


def select(kind: str, text: str) -> Skill | None:
    """None — запрос агенту ни к чему: ответа нет, модель не зовём."""
    fitting = [s for s in registry() if kind in s.kinds]
    scored = sorted(
        ((s.hits(text), i, s) for i, s in enumerate(fitting)), key=lambda x: (-x[0], x[1])
    )
    if scored and scored[0][0] > 0:
        return scored[0][2]
    return next((s for s in fitting if s.default), None)


def problems() -> list[str]:
    """Проверка реестра при запуске и в тестах: файлы на месте, инструменты существуют."""
    from agent import code, tools  # здесь, чтобы не тянуть инструменты при импорте навыков

    found: list[str] = []
    seen: set[str] = set()
    for s in registry():
        if s.id in seen:
            found.append(f"{s.id}: повтор")
        seen.add(s.id)
        if not (SKILLS / s.instructions).exists():
            found.append(f"{s.id}: нет файла {s.instructions}")
        found += [f"{s.id}: нет инструмента {t}" for t in s.tools if t not in tools.TOOLS]
        if s.model not in ("strong", "cheap", "code"):
            found.append(f"{s.id}: модель {s.model} не strong/cheap/code")
        if s.model == "code" and s.id not in code.HANDLERS:
            found.append(f"{s.id}: нет обработчика в agent/code.py")
    return found
