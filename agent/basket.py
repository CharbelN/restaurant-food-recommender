"""Patterns in the order history: dishes ordered together, and dishes that sell more in some weather."""

from __future__ import annotations

import pandas as pd


def mine_pairings(order_items: pd.DataFrame, min_support: float = 0.01, min_lift: float = 1.2) -> pd.DataFrame:
    """Association rules A -> B over all orders.

    support    = share of orders containing both A and B
    confidence = P(B in order | A in order)
    lift       = confidence / P(B); above 1 means A makes B more likely
    """
    baskets = order_items[["order_id", "item_id"]].drop_duplicates()
    n_orders = baskets.order_id.nunique()
    item_freq = baskets.item_id.value_counts() / n_orders

    pairs = baskets.merge(baskets, on="order_id", suffixes=("_a", "_b"))
    pairs = pairs[pairs.item_id_a != pairs.item_id_b]
    counts = pairs.groupby(["item_id_a", "item_id_b"]).size().rename("both").reset_index()

    counts["support"] = counts.both / n_orders
    counts["confidence"] = counts.both / counts.item_id_a.map(item_freq * n_orders)
    counts["lift"] = counts.confidence / counts.item_id_b.map(item_freq)

    rules = counts[(counts.support >= min_support) & (counts.lift >= min_lift)]
    return (
        rules.rename(columns={"item_id_a": "antecedent", "item_id_b": "consequent"})
        .sort_values(["lift", "confidence"], ascending=False)
        .reset_index(drop=True)[["antecedent", "consequent", "support", "confidence", "lift"]]
    )


def pairings_for(cart_items: list[str], rules: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """The best dishes to add to a cart, excluding dishes already in it."""
    if not cart_items:
        return rules.iloc[0:0]
    hits = rules[rules.antecedent.isin(cart_items) & ~rules.consequent.isin(cart_items)]
    return hits.sort_values("confidence", ascending=False).drop_duplicates("consequent").head(top_n)


def context_lift(store, daypart: str, temp_band: str, rain: bool, min_orders: int = 40) -> pd.DataFrame:
    """How much more each dish sells in this weather than at the same time of day in general.

    lift = P(dish in order | daypart, weather) / P(dish in order | daypart),
    smoothed towards 1 so that rare dishes do not get extreme values.
    """
    orders = store.orders[store.orders.daypart == daypart]
    if orders.empty:
        return pd.DataFrame(columns=["item_id", "lift", "share", "base", "n"])
    subset = orders[orders.temp_band == temp_band]
    if rain:
        rainy = subset[subset.condition == "rain"]
        if len(rainy) < min_orders:  # too few rainy orders in this band: use every rainy order of the daypart
            rainy = orders[orders.condition == "rain"]
        if len(rainy) >= min_orders:
            subset = rainy
    present = store.order_items[["order_id", "item_id"]].drop_duplicates()
    base_counts = present[present.order_id.isin(orders.order_id)].item_id.value_counts()
    sub_counts = present[present.order_id.isin(subset.order_id)].item_id.value_counts()
    out = pd.DataFrame({"base_count": base_counts}).join(pd.DataFrame({"sub_count": sub_counts})).fillna(0)
    out["base"] = out.base_count / len(orders)
    smoothing = 5
    out["share"] = (out.sub_count + smoothing * out.base) / (len(subset) + smoothing)
    out["lift"] = out.share / out.base
    out["n"] = len(subset)
    return out.reset_index(names="item_id")[["item_id", "lift", "share", "base", "n"]].sort_values("lift", ascending=False)


def weather_lift(store, daypart: str, temp_band: str, rain: bool) -> pd.DataFrame:
    """context_lift, computed once per loaded dataset and situation."""
    key = ("lift", daypart, temp_band, rain)
    if key not in store.cache:
        store.cache[key] = context_lift(store, daypart, temp_band, rain)
    return store.cache[key]


def pairing_rules(store) -> pd.DataFrame:
    """mine_pairings over the whole history, computed once per loaded dataset."""
    if "pairings" not in store.cache:
        store.cache["pairings"] = mine_pairings(store.order_items)
    return store.cache["pairings"]
