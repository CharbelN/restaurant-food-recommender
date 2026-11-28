"""Collaborative filtering: dishes that members with similar taste love, and this member has not tried."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agent.data import Store

FOOD_CATEGORIES = ("main", "starter", "dessert")


def suggest_new_dishes(store: Store, member_id: str, top_n: int = 3, neighbours: int = 20) -> list[str]:
    """Item ids ranked by how much the member's nearest neighbours (cosine similarity) order them.

    Only dishes the member ordered at most once, that are safe for them and are not sharing platters.
    """
    member_orders = store.orders.loc[store.orders.member_id != "", ["order_id", "member_id"]]
    lines = store.order_items.merge(member_orders, on="order_id")
    lines = lines[lines.item_id.map(lambda i: store.item[i]["category"]).isin(FOOD_CATEGORIES)]
    matrix = lines.pivot_table(index="member_id", columns="item_id", values="qty", aggfunc="sum", fill_value=0)
    if member_id not in matrix.index:
        return []

    norm = matrix.div(np.linalg.norm(matrix.values, axis=1), axis=0).fillna(0)
    similarity = pd.Series(norm.values @ norm.loc[member_id].values, index=matrix.index)
    nearest = similarity.drop(member_id).nlargest(neighbours)
    scores = (matrix.loc[nearest.index].T * nearest.values).sum(axis=1)
    candidates = scores[matrix.loc[member_id] <= 1].sort_values(ascending=False)

    member = store.member(member_id)
    result = []
    for item_id in candidates.index:
        if "platter" in store.item[item_id]["tags"] or not store.safe_for(item_id, member):
            continue
        result.append(item_id)
        if len(result) == top_n:
            break
    return result
