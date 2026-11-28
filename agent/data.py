"""Loads the restaurant data: menu, members, order history."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Store:
    """All data the recommender reads. Loaded once, reloaded after a new order is saved."""

    menu: pd.DataFrame
    members: pd.DataFrame
    orders: pd.DataFrame
    order_items: pd.DataFrame
    cache: dict = field(default_factory=dict, repr=False)  # results computed once per loaded dataset

    @cached_property
    def item(self) -> dict[str, dict]:
        return self.menu.set_index("item_id").to_dict("index")

    @cached_property
    def lines(self) -> pd.DataFrame:
        """Order lines joined with the context of their order (member, time of day, weather)."""
        columns = ["order_id", "member_id", "timestamp", "daypart", "guests", "temp_band", "condition"]
        return self.order_items.merge(self.orders[columns], on="order_id")

    def name(self, item_id: str) -> str:
        return self.item[item_id]["name"]

    def price(self, item_id: str) -> float:
        return float(self.item[item_id]["price"])

    def member(self, member_id: str | None) -> pd.Series | None:
        if not member_id:
            return None
        hit = self.members[self.members.member_id == member_id]
        return None if hit.empty else hit.iloc[0]

    def safe_for(self, item_id: str, guest: Mapping[str, Any] | None) -> bool:
        """False if the dish contains the guest's allergen, or is meat for a vegetarian."""
        if guest is None:
            return True
        info = self.item[item_id]
        if guest["allergy"] and guest["allergy"] in info["allergens"].split("|"):
            return False
        if guest["vegetarian"] and info["category"] in ("main", "starter", "breakfast"):
            return any(tag in info["tags"].split("|") for tag in ("vegetarian", "vegan"))
        return True


def _bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1"])


def load_store(data_dir: Path = DATA_DIR) -> Store:
    menu = pd.read_csv(data_dir / "menu.csv", keep_default_na=False)
    members = pd.read_csv(data_dir / "members.csv", keep_default_na=False, dtype={"phone": str})
    members["vegetarian"] = _bool(members["vegetarian"])
    orders = pd.read_csv(data_dir / "orders.csv", keep_default_na=False, parse_dates=["timestamp"])
    order_items = pd.read_csv(data_dir / "order_items.csv", keep_default_na=False)
    return Store(menu=menu, members=members, orders=orders, order_items=order_items)
