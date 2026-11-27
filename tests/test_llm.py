import time

import pytest

from agent import llm

OK = '{"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}'


def model(
    replies: list[tuple[int, str, float]], sleeps: list[float], monkeypatch: pytest.MonkeyPatch
) -> llm.OpenAICompatible:
    client = llm.OpenAICompatible("http://x", "k")
    monkeypatch.setattr(client, "_post", lambda body, timeout: replies.pop(0))
    monkeypatch.setattr(time, "sleep", sleeps.append)
    return client


def call(client: llm.OpenAICompatible, timeout: float = 30) -> llm.Reply:
    return client.chat("m", [], tools=None, timeout=timeout, max_tokens=10)


def test_daily_limit_fails_at_once_without_burning_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [(429, "tokens per day", 3600.0), (200, OK, 0.0)]
    sleeps: list[float] = []
    with pytest.raises(llm.LLMError, match="3600"):
        call(model(replies, sleeps, monkeypatch))
    assert sleeps == [] and len(replies) == 1


def test_minute_limit_waits_as_told(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    reply = call(model([(429, "per minute", 7.0), (200, OK, 0.0)], sleeps, monkeypatch))
    assert reply.finish == "stop" and sleeps == [7.0]


def test_without_retry_after_backoff_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    call(model([(503, "down", 0.0), (200, OK, 0.0)], sleeps, monkeypatch))
    assert sleeps == [llm.BACKOFF]
