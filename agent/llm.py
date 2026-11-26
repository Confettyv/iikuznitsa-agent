"""Модель по ключу: любой OpenAI-совместимый адрес (ai-gate и любой другой), с вызовом инструментов.

Голый urllib, ради одного POST зависимость не нужна. Повторы — только на сбоях
сервиса (429, 5xx, сеть), ошибки запроса сразу наверх.
"""

import json
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

SSL_CONTEXT = ssl.create_default_context()
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524})
RETRIES = 3
BACKOFF = 2.0


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Reply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0
    cached: int = 0
    out: int = 0
    model: str = ""
    finish: str = ""

    def as_message(self) -> dict[str, Any]:
        """Ответ модели обратно в историю: без него она не узнает свои же вызовы."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in self.tool_calls
            ]
        return message


class ChatModel(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        timeout: float,
        max_tokens: int,
        json_out: bool = False,
    ) -> Reply: ...


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def parse(payload: dict[str, Any], model: str) -> Reply:
    # Посредники иногда кладут ответ в {"data": {...}} — это тот же ответ, не ошибка
    if "choices" not in payload and isinstance(payload.get("data"), dict):
        payload = payload["data"]
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError(f"в ответе нет choices: {str(payload)[:200]}")
    first = _dict(choices[0])
    message = _dict(first.get("message"))
    usage = _dict(payload.get("usage"))
    calls = [
        ToolCall(
            id=str(c.get("id") or f"call_{i}"),
            name=str(_dict(c.get("function")).get("name") or ""),
            arguments=str(_dict(c.get("function")).get("arguments") or "{}"),
        )
        for i, c in enumerate(message.get("tool_calls") or [])
        if isinstance(c, dict)
    ]
    return Reply(
        content=str(message.get("content") or ""),
        tool_calls=calls,
        tokens_in=_int(usage.get("prompt_tokens")),
        cached=_int(_dict(usage.get("prompt_tokens_details")).get("cached_tokens")),
        out=_int(usage.get("completion_tokens")),
        model=str(payload.get("model") or model),
        finish=str(first.get("finish_reason") or ""),
    )


class OpenAICompatible:
    def __init__(self, base_url: str, key: str) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = key

    def _post(self, body: bytes, timeout: float) -> tuple[int, str, float]:
        request = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=SSL_CONTEXT) as r:
                return r.status, r.read().decode("utf-8", errors="replace"), 0.0
        except urllib.error.HTTPError as e:
            wait = e.headers.get("Retry-After", "")
            seconds = float(wait) if wait.strip().isdigit() else 0.0
            return e.code, e.read().decode("utf-8", errors="replace"), seconds

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        timeout: float,
        max_tokens: int,
        json_out: bool = False,
    ) -> Reply:
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        if tools:
            request["tools"] = tools
            request["parallel_tool_calls"] = True
        elif json_out:
            # deepseek без него иногда отвечает текстом и после круга исправления
            request["response_format"] = {"type": "json_object"}
        body = json.dumps(request, ensure_ascii=False).encode()
        deadline = time.monotonic() + timeout
        last = ""
        for attempt in range(RETRIES):
            left = deadline - time.monotonic()
            if left <= 1:
                break
            try:
                status, text, wait = self._post(body, left)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                status, text, wait = 0, f"сеть: {e}", 0.0
            if status == 200:
                try:
                    return parse(json.loads(text), model)
                except json.JSONDecodeError as e:
                    raise LLMError(f"ответ не JSON: {text[:200]}") from e
            last = f"HTTP {status}: {text[:200]}"
            if status in (401, 402, 403):
                raise LLMError(f"ключ не принят или кончился баланс ({last})")
            if status and status not in RETRY_STATUS:
                raise LLMError(last)
            if wait > deadline - time.monotonic() - 1:
                raise LLMError(f"лимит модели, повтор не раньше чем через {wait:.0f} с ({last})")
            if attempt < RETRIES - 1:
                pause = max(wait, BACKOFF * 2**attempt)
                time.sleep(min(pause, max(0.0, deadline - time.monotonic() - 1)))
        raise LLMError(f"модель не ответила: {last or 'время вышло'}")
