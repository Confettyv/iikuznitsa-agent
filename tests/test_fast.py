import pytest

from agent import fast


def test_price_of_named_product_is_answered_by_code() -> None:
    out = fast.answer("Добрый день! Сколько стоит Mailer?")
    assert out is not None
    assert out["usage"]["model"] == "код" and out["usage"]["in"] == 0
    assert out["offers"] and "₽" in out["messages"][0]["text"]


def test_renewals_are_not_offered_unless_asked() -> None:
    out = fast.answer("хочу купить mailer")
    assert out is not None
    assert out["messages"][0]["text"].startswith("Mailer Inc. Mailer: 2 варианта")


@pytest.mark.parametrize(
    "text",
    [
        "сколько стоит Mailer на 50 пользователей",
        "нужна защита почты и файлов на 50 сотрудников",
        "сколько стоит что-то несуществующее",
        "а аналог есть?",
        "не нужен Mailer",
    ],
)
def test_anything_unclear_goes_to_the_model(text: str) -> None:
    assert fast.answer(text) is None


def test_variants_plural() -> None:
    assert [fast.variants(n) for n in (1, 3, 11, 21, 81)] == [
        "1 вариант",
        "3 варианта",
        "11 вариантов",
        "21 вариант",
        "81 вариант",
    ]
