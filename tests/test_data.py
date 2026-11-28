from agent import basket, history
from agent.context import condition_for, fallback_context, temp_band_for
from agent.similar_guests import suggest_new_dishes
from tests.conftest import RAINY_DINNER


def test_weather_is_classified_into_bands_and_conditions():
    assert temp_band_for(33) == "hot" and temp_band_for(24) == "warm"
    assert temp_band_for(18) == "mild" and temp_band_for(10) == "cold"
    assert condition_for(61, 0.0) == "rain" and condition_for(3, 0.0) == "cloudy" and condition_for(0, 0.0) == "clear"


def test_monthly_average_is_used_when_the_weather_service_is_offline():
    ctx = fallback_context()
    assert ctx.source == "fallback" and 10 <= ctx.temp_c <= 32


def test_members_are_codes_not_real_people(store):
    assert store.members.name.str.fullmatch(r"Member \d{4}").all()
    assert store.members.phone.str.startswith("+961 00 ").all()


def test_history_has_no_coffee_with_lunch_or_dinner_meals(store):
    lines = store.lines[store.lines.daypart != "breakfast"]
    with_main = lines[lines.item_id.map(lambda i: store.item[i]["category"]) == "main"].order_id.unique()
    drinks = lines[lines.order_id.isin(with_main) & (lines.item_id == "R03")]
    assert drinks.empty  # no Iced Latte with a main course


def test_burger_and_fries_pairing_is_learned_from_history(store):
    rules = basket.mine_pairings(store.order_items)
    hit = rules[(rules.antecedent == "M01") & (rules.consequent == "D01")]
    assert not hit.empty and hit.lift.iloc[0] > 1.5


def test_soup_sells_more_when_it_is_cold_and_rainy(store):
    lift = basket.context_lift(store, RAINY_DINNER.daypart, RAINY_DINNER.temp_band, True).set_index("item_id").lift
    assert lift["S05"] > 1.5 and lift["E05"] < 1


def test_similar_guests_suggest_safe_dishes_the_member_rarely_ordered(store, regular):
    suggestions = suggest_new_dishes(store, regular, top_n=3)
    ordered = store.lines[store.lines.member_id == regular].groupby("item_id").qty.sum()
    assert suggestions
    assert all(ordered.get(i, 0) <= 1 for i in suggestions)
    assert all(store.safe_for(i, store.member(regular)) for i in suggestions)


def test_sent_order_is_appended_to_the_history(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "ORDERS_PATH", tmp_path / "orders.csv")
    monkeypatch.setattr(history, "ITEMS_PATH", tmp_path / "order_items.csv")
    history.save_order("T1-ABC", "MEM0001", 2, RAINY_DINNER, {"M01": 1, "D01": 2}, 21.0, {"D01"})
    assert "T1-ABC,MEM0001" in (tmp_path / "orders.csv").read_text()
    items = (tmp_path / "order_items.csv").read_text()
    assert "T1-ABC,D01,2,ai" in items and "T1-ABC,M01,1,staff" in items
