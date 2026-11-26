"""Проверка JSON по схеме: то подмножество JSON Schema, которым написаны skills/schemas.

Библиотека jsonschema тянет за собой rpds-py на Rust и ещё три пакета. Нам хватает
type, enum, required, properties, additionalProperties, items, длин, границ, pattern и
$ref на соседний файл — это семьдесят строк.
"""

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

SCHEMAS = Path(__file__).resolve().parent.parent / "skills" / "schemas"

_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


@cache
def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((SCHEMAS / name).read_text(encoding="utf-8"))
    return data


def _is(value: Any, kind: str) -> bool:
    # bool в Python — подкласс int: True не должен пройти как число
    if kind in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, _TYPES[kind])


def errors(value: Any, schema: dict[str, Any] | str, path: str = "$") -> list[str]:
    """Пустой список — значение подходит. Иначе по строке на ошибку с путём до поля."""
    if isinstance(schema, str):
        schema = load(schema)
    if "$ref" in schema:
        return errors(value, load(schema["$ref"]), path)
    found: list[str] = []
    kinds = schema.get("type")
    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if not any(_is(value, k) for k in kinds):
            return [f"{path}: ожидался {'|'.join(kinds)}, пришёл {type(value).__name__}"]
    if "enum" in schema and not any(
        value == option and type(value) is type(option) for option in schema["enum"]
    ):
        return [f"{path}: {value!r} не из {schema['enum']}"]
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            found.append(f"{path}: короче {schema['minLength']} знаков")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            found.append(f"{path}: длиннее {schema['maxLength']} знаков")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            found.append(f"{path}: не по образцу {schema['pattern']}")
    if _is(value, "number"):
        if "minimum" in schema and value < schema["minimum"]:
            found.append(f"{path}: меньше {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            found.append(f"{path}: больше {schema['maximum']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            found.append(f"{path}: меньше {schema['minItems']} элементов")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            found.append(f"{path}: больше {schema['maxItems']} элементов")
        if "items" in schema:
            for i, item in enumerate(value):
                found += errors(item, schema["items"], f"{path}[{i}]")
    if isinstance(value, dict):
        props: dict[str, Any] = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                found.append(f"{path}.{key}: нет поля")
        for key, item in value.items():
            if key in props:
                found += errors(item, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                found.append(f"{path}.{key}: лишнее поле")
    return found
