"""Saves sent orders into the order history, so the next recommendations learn from them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from agent.context import Context
from agent.data import DATA_DIR

ORDERS_PATH = DATA_DIR / "orders.csv"
ITEMS_PATH = DATA_DIR / "order_items.csv"


def _append(path: Path, rows: pd.DataFrame) -> None:
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)


def save_order(order_id: str, member_id: str | None, guests: int, ctx: Context, cart: dict[str, int],
               total: float, ai_items: set[str]) -> None:
    """Append one order and its lines. Lines added from an AI suggestion are marked source='ai'."""
    order = pd.DataFrame([{
        "order_id": order_id,
        "member_id": member_id or "",
        "timestamp": ctx.timestamp.isoformat(timespec="minutes"),
        "daypart": ctx.daypart,
        "weekday": ctx.weekday,
        "guests": guests,
        "total": round(total, 2),
        "temp_c": round(ctx.temp_c, 1),
        "temp_band": ctx.temp_band,
        "condition": ctx.condition,
    }])
    lines = pd.DataFrame([
        {"order_id": order_id, "item_id": item_id, "qty": qty, "source": "ai" if item_id in ai_items else "staff"}
        for item_id, qty in cart.items()
    ])
    _append(ORDERS_PATH, order)
    _append(ITEMS_PATH, lines)
