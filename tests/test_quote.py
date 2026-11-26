from agent.web import quote


def test_pack_offer_counts_packs_not_users() -> None:
    q = quote(11, 50)
    assert q is not None
    assert (q["qty"], q["total"], q["vat"]) == (1, 4000, 721.31)
    more = quote(11, 51)
    assert more is not None and more["qty"] == 2


def test_registry_offer_per_user_without_vat() -> None:
    q = quote(20, 30)
    assert q is not None
    assert (q["qty"], q["total"], q["vat"]) == (30, 15000, None)
    assert "без НДС" in q["vat_note"]


def test_unavailable_offer_has_no_quote() -> None:
    assert quote(13, 50) is None
