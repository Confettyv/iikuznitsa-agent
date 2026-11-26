from pathlib import Path

import pytest

from agent.build_index import build
from agent.catalog import Catalog


@pytest.fixture(scope="module")
def catalog(tmp_path_factory: pytest.TempPathFactory) -> Catalog:
    db = tmp_path_factory.mktemp("idx") / "catalog.sqlite3"
    assert build(Path(__file__).parent / "fixtures" / "feed.xml", db) == 5
    return Catalog(db)


def test_search_groups_variants(catalog: Catalog) -> None:
    group = catalog.search("нужен Mailer на 50 человек")[0]
    assert group.grp == 100
    assert len(group.offers) == 4
    assert group.title == "Mailer Inc. Mailer"


def test_axes_list_only_differing_params(catalog: Catalog) -> None:
    axes = catalog.group(100).axes()
    assert set(axes) == {"Срок действия", "Тип лицензии", "К-во пользователей до", "Тип продукта"}
    assert axes["К-во пользователей до"] == ["10", "50"]


def test_narrow_picks_least_users_tier_above_request(catalog: Catalog) -> None:
    group = catalog.group(100).narrow(
        {"К-во пользователей до": "30", "Тип лицензии": "Продление", "Срок действия": "12 мес."}
    )
    assert [o.id for o in group.offers] == [12]


def test_unavailable_offer_has_no_price(catalog: Catalog) -> None:
    offer = catalog.offer(13)
    assert offer is not None
    assert offer.card()["price"] is None


def test_domestic_basis_and_analogs(catalog: Catalog) -> None:
    offer = catalog.offer(10)
    assert offer is not None
    analogs = catalog.analogs(offer)
    assert [g.grp for g in analogs] == [200]
    assert analogs[0].offers[0].domestic == "реестр отечественного ПО № 777"


def test_domestic_only_search(catalog: Catalog) -> None:
    assert [g.grp for g in catalog.search("сервер", domestic=True)] == [200]
