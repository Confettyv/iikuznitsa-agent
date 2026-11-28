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


@pytest.mark.parametrize(
    ("text", "topic"),
    [
        ("Где взять ключ после оплаты?", "ключи дистрибутивы"),
        ("Как получить закрывающие документы?", "закрывающие документы акт упд"),
        ("Нужен УПД по заказу", "закрывающие документы акт упд"),
        ("Хочу отменить заказ", "отмена заказа"),
        ("Забыл пароль от кабинета", "пароль вход кабинет"),
        ("Не помню пароль", "пароль вход кабинет"),
        ("Работаете по ЭДО?", "эдо электронный документооборот"),
        ("Как продлить лицензию?", "продление лицензии"),
        ("Можно подключить ЭДО?", "эдо электронный документооборот"),
    ],
)
def test_help_questions_are_answered_by_code_with_article(text: str, topic: str) -> None:
    res = fast.answer(text)
    assert res and res["steps"][0]["args"]["query"] == topic
    assert "https://docs.softline.com/ru-ru/lk/" in res["messages"][0]["text"]


@pytest.mark.parametrize(
    "text",
    [
        "Сколько стоит Kaspersky Password Manager",
        "Нужен менеджер паролей",
        "Выставите счёт на ООО",
        "Нужна система ЭДО для компании",
        "Нужна программа для электронного документооборота",
        "Восстановить пароль от Kaspersky Password Manager",
        "Нужна программа для бухгалтерских документов",
        "Программа для возврата товаров",
        "Как продлить Kaspersky на 50 устройств",
    ],
)
def test_product_and_invoice_questions_skip_help(text: str) -> None:
    res = fast.answer(text)
    assert not res or res["steps"][0]["tool"] != "store_info"


def test_saved_manager_answer_is_reused_for_the_same_question() -> None:
    saved = [{"q": "Можно оплатить заказ частями в рассрочку?", "a": "Да, через менеджера."}]
    res = fast.answer("а можно оплатить частями в рассрочку", saved)
    assert res and res["steps"][0]["tool"] == "confirmed_answers"
    assert "подтверждён менеджером" in res["messages"][0]["text"]
    assert fast.answer("Сколько стоит Mailer на 50 пользователей", saved) is None
