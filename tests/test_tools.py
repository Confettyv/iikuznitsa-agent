from agent.tools import Ctx, call


def test_store_info_matches_word_forms() -> None:
    out = call(Ctx(0, {}), "store_info", '{"topic": "срок получения лицензии"}', cap=4000)
    assert "доставка сроки" in out


def test_analogs_say_if_product_is_russian() -> None:
    out = call(Ctx(0, {}), "russian_analogs", '{"offer_id": 20}', cap=4000)
    assert "product_is_russian" in out and "реестр" in out


def test_category_fits_users_and_budget_with_new_licenses_only() -> None:
    args = '{"category": 1, "users": 50, "budget": 4500}'
    out = call(Ctx(0, {}), "category_products", args, cap=4000)
    assert '"offer": 11' in out and '"total": 4000' in out
    assert '"offer": 12' not in out and '"offer": 20' not in out
