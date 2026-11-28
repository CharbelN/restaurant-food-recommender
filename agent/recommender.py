"""Machine-learning step of the recommendation: score every dish on the menu for one table.

Signals, all learned from the order history:
  taste     how often this member ordered the dish
  similar   members with similar taste love it and this member rarely tried it (collaborative filtering)
  weather   it sells more than usual in this weather at this time of day
  pairing   it is often ordered with what is already in the order (association rules)
  popular   share of orders at this time of day that contain it
  occasion  sharing dishes for 3+ guests, and the preferences the guest gave the waiter
Order balance adds what a waiter knows: one main per guest, starters first, no coffee with a main course
(the same rules as data/knowledge/food_pairing.md).

Dishes the guest cannot eat are removed before scoring. The best candidates and their evidence are then
given to the LLM (agent/ai_chooser.py); ml_top() is the choice used when the LLM is not available.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent import basket
from agent.context import Context
from agent.data import Store
from agent.similar_guests import suggest_new_dishes

BADGES = {
    "taste": "❤️ Their favourite",
    "similar": "✨ New for them",
    "weather": "🌦️ Weather pick",
    "pairing": "🤝 Goes with the order",
    "popular": "🔥 Popular now",
    "occasion": "👥 For the table",
}
DAYPART_WORD = {"breakfast": "breakfast", "lunch": "lunch", "dinner": "dinner"}
PREFERENCES = ["likes spicy", "healthy choices", "sweet tooth", "no dessert"]


@dataclass(frozen=True)
class Table:
    """What the waiter knows about the table."""

    guests: int = 2
    member_id: str | None = None
    cart: dict[str, int] = field(default_factory=dict)
    preferences: frozenset[str] = frozenset()
    allergy: str = ""  # told at the table, added to the member's file
    vegetarian: bool = False


@dataclass
class DishPick:
    item_id: str
    name: str
    category: str
    price: float
    score: float
    badge: str
    reasons: list[str] = field(default_factory=list)  # the strongest reasons, shown on the card
    evidence: list[str] = field(default_factory=list)  # every signal with its number, given to the LLM
    tags: str = ""


def _allowed_categories(ctx: Context, cart_categories: set[str]) -> set[str]:
    if ctx.daypart != "breakfast":
        return {"starter", "main", "side", "drink", "dessert", "coffee"}
    allowed = {"breakfast", "drink", "coffee"}
    if cart_categories & {"main", "starter"}:  # a lunch dish ordered in the morning: sides fit too
        allowed |= {"side", "dessert"}
    return allowed


def _order_balance(category: str, tags: list[str], guests: int, cart_categories: set[str]) -> float:
    """Score adjustment for what the order still needs, as a waiter would see it."""
    has_main = bool(cart_categories & {"main", "breakfast"})
    has_food = bool(cart_categories & {"main", "starter", "side"})
    adjustment = 0.0
    if category in ("main", "breakfast"):
        adjustment = -0.6 if has_main else 0.5
    elif category in ("drink", "coffee") and not cart_categories & {"drink", "coffee"}:
        adjustment = 0.3
    elif category in ("dessert", "coffee") and has_main:
        adjustment = 0.25
    if "platter" in tags and guests < 3:
        adjustment -= 0.6
    if has_food and "dessert" not in cart_categories and ("coffee" in tags or category == "coffee"):
        adjustment -= 0.9  # coffee comes with dessert, not with a burger
    if category == "starter" and has_main:
        adjustment -= 0.5  # starters come first
    return adjustment


def score_dishes(store: Store, ctx: Context, table: Table) -> list[DishPick]:
    """Every safe dish with its score and evidence, best first."""
    member = store.member(table.member_id)
    guest = {
        "allergy": table.allergy or (member["allergy"] if member is not None else ""),
        "vegetarian": table.vegetarian or (bool(member["vegetarian"]) if member is not None else False),
    }
    cart_categories = {store.item[i]["category"] for i in table.cart}
    menu = store.menu[store.menu.category.isin(_allowed_categories(ctx, cart_categories))]
    if "no dessert" in table.preferences:
        menu = menu[menu.category != "dessert"]
    menu = menu[~menu.item_id.isin(table.cart) & menu.item_id.map(lambda i: store.safe_for(i, guest))]

    lift = basket.weather_lift(store, ctx.daypart, ctx.temp_band, ctx.is_rain).set_index("item_id")
    taste: dict[str, int] = {}
    similar: list[str] = []
    if member is not None:
        taste = store.lines[store.lines.member_id == table.member_id].groupby("item_id").qty.sum().to_dict()
        similar = suggest_new_dishes(store, table.member_id, top_n=3)
    top_taste = max(taste.values(), default=1)
    rules = basket.pairings_for(list(table.cart), basket.pairing_rules(store), top_n=20)
    paired_with = {r.consequent: (r.confidence, r.antecedent) for r in rules.itertuples()}
    weather_word = "rain" if ctx.is_rain else f"{ctx.temp_band} weather"
    daypart_word = DAYPART_WORD.get(ctx.daypart, ctx.daypart)

    picks = []
    for row in menu.itertuples():
        item_id, tags = row.item_id, row.tags.split("|")
        signals: dict[str, tuple[float, str]] = {}
        if taste.get(item_id):
            signals["taste"] = (1.2 * taste[item_id] / top_taste, f"They ordered it {taste[item_id]} times before")
        if item_id in similar:
            signals["similar"] = (0.8 - 0.1 * similar.index(item_id),
                                  "Guests with similar taste love it - they haven't tried it yet")
        item_lift = float(lift.lift.get(item_id, 1.0))
        if item_lift >= 1.15:
            signals["weather"] = (min(item_lift - 1, 2.0) * 0.6, f"Sells {item_lift:.1f}x more than usual in {weather_word}")
        if item_id in paired_with:
            confidence, with_item = paired_with[item_id]
            signals["pairing"] = (1.1 * confidence + 0.2,
                                  f"Often ordered with {store.name(with_item)} ({confidence:.0%} of the time)")
        share = float(lift.share.get(item_id, 0.0))
        signals["popular"] = (min(share * 2, 0.4), f"In {share:.0%} of orders at {daypart_word}")
        occasion = 0.0
        if table.guests >= 3 and "sharing" in tags:
            occasion += 0.5
        if "likes spicy" in table.preferences and "spicy" in tags:
            occasion += 0.6
        if "healthy choices" in table.preferences and {"healthy", "vegan", "fresh"} & set(tags):
            occasion += 0.5
        if "sweet tooth" in table.preferences and row.category == "dessert":
            occasion += 0.6
        if occasion:
            sharing = table.guests >= 3 and "sharing" in tags
            signals["occasion"] = (occasion, f"Fits the table: {table.guests} guests" if sharing
                                   else "Matches what the guest told the waiter")

        score = sum(value for value, _ in signals.values()) + _order_balance(row.category, tags, table.guests, cart_categories)
        ordered = sorted(signals.items(), key=lambda kv: kv[1][0], reverse=True)
        main_reasons = [(key, text) for key, (value, text) in ordered if value > 0.05 and key != "popular"]
        main_reasons = main_reasons or [("popular", signals["popular"][1])]
        picks.append(DishPick(
            item_id=item_id, name=row.name, category=row.category, price=float(row.price), score=round(score, 3),
            badge=BADGES[main_reasons[0][0]], reasons=[text for _, text in main_reasons[:2]],
            evidence=[text for _, (value, text) in ordered if value > 0.01], tags=row.tags,
        ))
    return sorted(picks, key=lambda p: p.score, reverse=True)


def ml_top(picks: list[DishPick], k: int = 4) -> list[DishPick]:
    """Best scores, spread over the menu: at most 2 per category, 1 side and 1 drink."""
    chosen, per_group = [], {}
    for pick in sorted(picks, key=lambda p: p.score, reverse=True):
        group = "drink" if pick.category in ("drink", "coffee") else pick.category
        if per_group.get(group, 0) >= (1 if group in ("side", "drink") else 2):
            continue
        chosen.append(pick)
        per_group[group] = per_group.get(group, 0) + 1
        if len(chosen) == k:
            break
    return chosen
