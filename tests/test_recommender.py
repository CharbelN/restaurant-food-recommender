import json

from agent import ai_chooser, llm
from agent.recommender import Table, ml_top, score_dishes
from tests.conftest import HOT_LUNCH, RAINY_DINNER, WARM_DINNER


def test_allergies_and_diet_are_always_respected(store):
    for allergy in ("gluten", "dairy", "sesame", "fish"):
        picks = score_dishes(store, RAINY_DINNER, Table(guests=2, allergy=allergy, vegetarian=True))
        guest = {"allergy": allergy, "vegetarian": True}
        assert picks and all(store.safe_for(p.item_id, guest) for p in picks)


def test_member_file_allergy_is_respected(store):
    member = store.members[store.members.allergy == "dairy"].iloc[0]
    picks = score_dishes(store, RAINY_DINNER, Table(member_id=member.member_id))
    assert all("dairy" not in store.item[p.item_id]["allergens"].split("|") for p in picks)


def test_recommendations_are_personal_and_explained(store, regular):
    walk_in = ml_top(score_dishes(store, RAINY_DINNER, Table()))
    member = ml_top(score_dishes(store, RAINY_DINNER, Table(member_id=regular)))
    assert [p.item_id for p in walk_in] != [p.item_id for p in member]
    assert any("ordered it" in reason for p in member for reason in p.reasons)
    assert all(p.reasons and p.evidence and p.badge for p in member)


def test_weather_changes_the_recommendation(store):
    hot = {p.item_id for p in ml_top(score_dishes(store, HOT_LUNCH, Table()), k=6)}
    rainy = {p.item_id for p in ml_top(score_dishes(store, RAINY_DINNER, Table()), k=6)}
    assert hot != rainy and "S05" in rainy


def test_burger_gets_fries_and_a_cold_drink_never_coffee(store):
    picks = ml_top(score_dishes(store, WARM_DINNER, Table(cart={"M01": 1})))
    ids = [p.item_id for p in picks]
    assert "M01" not in ids and "D01" in ids
    assert not any("coffee" in p.tags or p.category == "coffee" for p in picks)


def test_sharing_dishes_for_big_tables(store):
    picks = ml_top(score_dishes(store, WARM_DINNER, Table(guests=6)), k=5)
    assert any("sharing" in p.tags for p in picks)


BURGER_NO_GLUTEN = Table(cart={"M01": 1}, allergy="gluten")


def _candidates(store):
    candidates = score_dishes(store, WARM_DINNER, BURGER_NO_GLUTEN)[:10]
    side = next(c.item_id for c in candidates if c.category == "side")
    drink = next(c.item_id for c in candidates if c.category == "drink")
    return candidates, side, drink


def _choose_with_answer(store, monkeypatch, candidates, answer):
    text = json.dumps(answer) if isinstance(answer, dict) else answer
    monkeypatch.setattr(llm, "ask", lambda prompt, system: (text, "Groq") if text else None)
    return ai_chooser.choose(store, WARM_DINNER, BURGER_NO_GLUTEN, candidates, use_llm=True)


def test_ai_can_only_pick_from_the_safe_candidates(store, monkeypatch):
    candidates, side, drink = _candidates(store)
    answer = {
        "picks": [{"id": "M04", "why": "great"}, {"id": side, "why": "the usual side with a burger"},
                  {"id": drink, "why": "a cold drink with the meal"}],
        "line": "Fries and a drink with your Classic Burger?",
    }
    choice = _choose_with_answer(store, monkeypatch, candidates, answer)
    assert choice.chosen_by == "Groq"
    assert [p.item_id for p in choice.picks] == [side, drink]  # M04 (pizza, gluten) is not a candidate
    assert any("M04" in issue for issue in choice.issues)


def test_invented_numbers_in_a_reason_are_replaced_by_the_evidence(store, monkeypatch):
    candidates, side, drink = _candidates(store)
    answer = {
        "picks": [{"id": side, "why": "chosen by 99% of guests"}, {"id": drink, "why": "a classic pairing"}],
        "line": "How about these?",
    }
    choice = _choose_with_answer(store, monkeypatch, candidates, answer)
    by_id = {c.item_id: c for c in candidates}
    assert choice.picks[0].reasons == by_id[side].reasons
    assert choice.picks[1].reasons == ["a classic pairing"]


def test_unusable_ai_answer_falls_back_to_machine_learning(store, monkeypatch):
    candidates, _, _ = _candidates(store)
    choice = _choose_with_answer(store, monkeypatch, candidates, "Sorry, I cannot help with that.")
    assert choice.chosen_by == "machine learning"
    assert {p.item_id for p in choice.picks} <= {c.item_id for c in candidates}
    choice = _choose_with_answer(store, monkeypatch, candidates, None)  # no provider answered
    assert choice.chosen_by == "machine learning" and choice.picks
