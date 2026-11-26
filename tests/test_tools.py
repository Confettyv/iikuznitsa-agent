from agent.tools import Ctx, call


def test_store_info_matches_word_forms() -> None:
    out = call(Ctx(0, {}), "store_info", '{"topic": "срок получения лицензии"}', cap=4000)
    assert "доставка сроки" in out


def test_analogs_say_if_product_is_russian() -> None:
    out = call(Ctx(0, {}), "russian_analogs", '{"offer_id": 20}', cap=4000)
    assert "product_is_russian" in out and "реестр" in out
