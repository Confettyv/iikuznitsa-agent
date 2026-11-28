import json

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


def test_variants_translate_new_license_and_years_to_catalog_values() -> None:
    args = {
        "group": 100,
        "chosen": {
            "Тип лицензии": "Новая лицензия",
            "Срок действия": "2 года",
            "К-во пользователей до": "50",
        },
    }
    out = call(Ctx(0, {}), "product_variants", json.dumps(args, ensure_ascii=False), cap=4000)
    assert '"id": 13' in out
    assert '"variants_left": 1' in out


def test_variants_accept_numbers_from_model() -> None:
    args = {"group": 100, "chosen": {"Тип лицензии": "Новая лицензия", "К-во пользователей до": 50}}
    out = call(Ctx(0, {}), "product_variants", json.dumps(args, ensure_ascii=False), cap=4000)
    assert '"error"' not in out and '"variants_left"' in out


def test_store_info_gives_article_link() -> None:
    out = call(Ctx(0, {}), "store_info", '{"topic": "ключи дистрибутивы"}', cap=4000)
    assert "docs.softline.com/ru-ru/lk/fulfillment" in out


def test_store_info_finds_vat_by_short_word() -> None:
    out = call(Ctx(0, {}), "store_info", '{"topic": "НДС"}', cap=4000)
    assert "НДС 22%" in out and "реестр" in out
