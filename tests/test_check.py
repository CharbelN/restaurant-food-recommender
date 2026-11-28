from agent import check, rag

MENU = ["Hummus", "Fresh Lemonade", "Knefeh", "Classic Burger", "French Fries"]


def facts(**kwargs):
    return check.make_facts(numbers=[55, 4], dishes=["French Fries"], context_dishes=["Classic Burger"], **kwargs)


def test_a_text_that_only_uses_the_evidence_passes():
    assert check.validate("French Fries go with your Classic Burger, chosen 55% of the time.", facts(), MENU).ok


def test_invented_numbers_dishes_and_claims_are_rejected():
    assert not check.validate("French Fries, chosen 90% of the time.", facts(), MENU).ok
    assert not check.validate("French Fries and a Knefeh to finish.", facts(), MENU).ok
    assert not check.validate("Award-winning French Fries.", facts(), MENU).ok
    assert not check.validate("I'm sorry, but I can't help with that.", facts(), MENU).ok


def test_a_reason_may_skip_the_dish_name_when_allowed():
    assert check.validate("A classic side for a burger.", facts(require_dish=False), MENU).ok
    assert not check.validate("A classic side for a burger.", facts(), MENU).ok


def test_long_texts_are_rejected():
    assert not check.validate("French Fries " * 30, facts(max_words=20), MENU).ok


def test_retrieval_finds_the_food_pairing_rules():
    hits = rag.retrieve("burger fries drinks with food coffee", k=3)
    assert any(chunk.doc == "food pairing" for chunk, _ in hits)
