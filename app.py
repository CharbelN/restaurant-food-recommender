"""Restaurant POS with AI food recommendation.   Run:  streamlit run app.py

Left: the order ticket (member or walk-in guest, guests, table, preferences, order lines, total).
Right: the AI recommendations and the menu by category.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from agent.ai_chooser import AiChoice, choose
from agent.history import save_order
from agent.recommender import PREFERENCES, Table, score_dishes
from ui import get_store, money, refresh_data, sidebar_settings

st.set_page_config(page_title="AI Food Recommendation POS", page_icon="🍽️", layout="wide",
                   initial_sidebar_state="collapsed")

CATEGORIES = {  # category -> (tab label, colour of the tab's left border)
    "breakfast": ("Breakfast", "#FDB022"),
    "starter": ("Starters", "#22C55E"),
    "main": ("Mains", "#114B87"),
    "side": ("Sides", "#7093B7"),
    "drink": ("Drinks", "#09A7E0"),
    "dessert": ("Desserts", "#EC2379"),
    "coffee": ("Hot drinks", "#743F94"),
}
ALLERGIES = ["", "gluten", "dairy", "sesame", "fish", "egg"]
N_CANDIDATES = 10
DISHES_PER_ROW = 4
NEW_ORDER_DEFAULTS = {"member_id": "", "guests": 2, "table": 1, "allergy": "", "vegetarian": False, "preferences": []}

css = (Path(__file__).parent / "static" / "pos.css").read_text(encoding="utf-8")
css += "".join(f"div.st-key-cat_{cat} button {{ border-left: 7px solid {colour}; }}" for cat, (_, colour) in CATEGORIES.items())
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

settings = sidebar_settings()
store = get_store()
ctx = settings.ctx
state = st.session_state


def new_order() -> None:
    state.order_ref = uuid.uuid4().hex[:5].upper()
    state.cart, state.ai_items = {}, set()
    clear_recommendation()
    for key, value in NEW_ORDER_DEFAULTS.items():
        state[key] = value


def clear_recommendation() -> None:
    state.candidates, state.choice = [], None


def add_to_order(item_id: str, from_ai: bool = False) -> None:
    state.cart[item_id] = state.cart.get(item_id, 0) + 1
    if from_ai:
        state.ai_items.add(item_id)


def send_order(total: float) -> None:
    """Send to the kitchen: the order is saved in the history, so future recommendations learn from it."""
    save_order(f"T{state.table}-{state.order_ref}", state.member_id or None, state.guests, ctx, dict(state.cart),
               total, set(state.ai_items))
    refresh_data()
    st.toast(f"Order {state.order_ref} sent to the kitchen and saved to the history.", icon="✅")
    new_order()


def current_table() -> Table:
    return Table(guests=state.guests, member_id=state.member_id or None, cart=dict(state.cart),
                 preferences=frozenset(state.preferences), allergy=state.allergy, vegetarian=state.vegetarian)


def recommend() -> None:
    table = current_table()
    state.candidates = score_dishes(store, ctx, table)[:N_CANDIDATES]
    state.choice = choose(store, ctx, table, state.candidates, settings.use_llm)


def render_ticket(member: pd.Series | None) -> None:
    st.markdown(
        f"<div class='order-head'>Order # <span>{state.order_ref}</span></div>"
        f"<div class='order-sub'>{datetime.now():%d %b %Y, %H:%M}</div>"
        f"<div class='ctx-pill'>{ctx.label}</div>",
        unsafe_allow_html=True,
    )
    labels = {"": "👤 As a Guest (walk-in)"} | {
        row.member_id: f"⭐ {row.name} · {row.phone}" for row in store.members[["member_id", "name", "phone"]].itertuples()
    }
    st.selectbox("Member", list(labels), key="member_id", label_visibility="collapsed", on_change=clear_recommendation,
                 format_func=lambda m: labels.get(m, str(m)))
    if member is not None:
        chips = [f"{int((store.orders.member_id == state.member_id).sum())} visits"]
        if member["allergy"]:
            chips.append(f"⚠️ allergic to {member['allergy']}")
        if member["vegetarian"]:
            chips.append("🥗 vegetarian")
        st.markdown("".join(f"<span class='chip{' warn' if '⚠️' in c else ''}'>{c}</span>" for c in chips),
                    unsafe_allow_html=True)

    guests_col, table_col = st.columns(2)
    guests_col.number_input("👥 Guests", 1, 12, key="guests", on_change=clear_recommendation)
    table_col.number_input("🍽️ Table", 1, 60, key="table")
    with st.expander("Guest preferences (told at the table)"):
        st.selectbox("Allergy", ALLERGIES, key="allergy", format_func=lambda a: a or "None", on_change=clear_recommendation)
        st.toggle("Vegetarian", key="vegetarian", on_change=clear_recommendation)
        st.multiselect("Preferences", PREFERENCES, key="preferences", on_change=clear_recommendation)

    if not state.cart:
        st.markdown("<div class='order-sub empty-ticket'>No items yet. Tap a dish, or press ✨ AI Recommend.</div>",
                    unsafe_allow_html=True)
    for item_id, qty in list(state.cart.items()):
        from_ai = item_id in state.ai_items
        name_col, minus_col, plus_col = st.columns([6, 1, 1], vertical_alignment="center")
        name_col.markdown(
            f"<div class='line{' ai' if from_ai else ''}'><span>{qty}&nbsp;&nbsp;{store.name(item_id)}"
            f"{' ✨' if from_ai else ''}</span><span>{money(store.price(item_id) * qty)}</span></div>",
            unsafe_allow_html=True,
        )
        if minus_col.button("−", key=f"minus_{item_id}"):
            state.cart[item_id] -= 1
            if state.cart[item_id] <= 0:
                del state.cart[item_id]
                state.ai_items.discard(item_id)
            st.rerun()
        if plus_col.button("+", key=f"plus_{item_id}"):
            add_to_order(item_id)
            st.rerun()

    total = sum(store.price(i) * q for i, q in state.cart.items())
    from_ai_total = sum(store.price(i) * q for i, q in state.cart.items() if i in state.ai_items)
    st.markdown(
        f"<div class='row-pill'>Subtotal<b>{money(total)}</b></div>"
        f"<div class='row-pill'>✨ Added from AI picks<b>{money(from_ai_total)}</b></div>"
        f"<div class='total-pill'>Total<span>{money(total)}</span></div>",
        unsafe_allow_html=True,
    )

    ai_col, send_col, new_col = st.columns(3)
    if ai_col.button("✨\n\nAI Recommend", key="ai_btn", width="stretch"):
        with st.spinner("Finding the best dishes for this table..."):
            recommend()
        st.rerun()
    send_col.button("➤\n\nSend", key="send_btn", width="stretch", disabled=not state.cart, on_click=send_order,
                    args=(total,))
    new_col.button("＋\n\nNew order", key="new_btn", width="stretch", on_click=new_order)


def render_explanation(choice: AiChoice) -> None:
    chosen = {p.item_id for p in choice.picks}
    st.markdown("**1 · Machine learning: safe candidates and their evidence** (from the order history)")
    st.dataframe(
        pd.DataFrame([{"AI pick": "✅" if c.item_id in chosen else "", "dish": c.name, "ML score": c.score,
                       "evidence": " · ".join(c.evidence)} for c in state.candidates]),
        hide_index=True, width="stretch",
    )
    if choice.sources:
        st.markdown("**2 · Retrieval: pairing-guide rules given to the AI** - " + ", ".join(choice.sources))
    if choice.prompt:
        st.markdown(f"**3 · Generative AI ({choice.chosen_by}): the exact prompt**")
        st.code(choice.prompt, language=None)
    if choice.issues:
        st.markdown("**4 · Fact check: what was corrected**")
        for issue in choice.issues:
            st.caption(f"⚠️ {issue}")


def render_recommendations(member: pd.Series | None) -> None:
    choice: AiChoice = state.choice
    who = member["name"] if member is not None else f"this guest (table of {state.guests})"
    with st.container(key="ai_panel"):
        st.markdown(f"<div class='ai-title'>✨ AI picks for {who}</div><div class='ai-line'>💬 “{choice.line}”</div>",
                    unsafe_allow_html=True)
        for column, pick in zip(st.columns(len(choice.picks)), choice.picks, strict=True):
            with column.container(key=f"pickcard_{pick.item_id}"):
                evidence = [e for e in pick.evidence[:2] if e not in pick.reasons[:1]]
                st.markdown(
                    f"<span class='badge'>{pick.badge}</span>"
                    f"<div class='pick-name'>{pick.name}</div><div class='pick-price'>{money(pick.price)}</div>"
                    + "".join(f"<div class='pick-why'>💡 {r}</div>" for r in pick.reasons[:1])
                    + "".join(f"<div class='pick-evidence'>📊 {e}</div>" for e in evidence),
                    unsafe_allow_html=True,
                )
                added = pick.item_id in state.cart
                if st.button("✓ Added" if added else "＋ Add to order", key=f"pick_{pick.item_id}", width="stretch",
                             disabled=added):
                    add_to_order(pick.item_id, from_ai=True)
                    st.rerun()
        if choice.chosen_by == "machine learning":
            st.caption("📊 Chosen by machine learning only (AI switched off, or its answer did not pass the check) · "
                       "allergy and diet are always respected")
        else:
            st.caption(f"🤖 {choice.chosen_by} chose these from {len(state.candidates)} safe candidates found by "
                       "machine learning, using their evidence and the pairing guide · every reason is fact-checked · "
                       "no name or personal data is sent to the AI")
        with st.expander("🧠 How the AI decided"):
            render_explanation(choice)


def render_menu(member: pd.Series | None) -> None:
    available = [c for c in CATEGORIES if c != "breakfast" or ctx.daypart == "breakfast"]
    if state.category not in available:
        state.category = available[0]
    for column, category in zip(st.columns(len(available)), available, strict=True):
        if column.button(CATEGORIES[category][0], key=f"cat_{category}", width="stretch"):
            state.category = category
            st.rerun()
    st.markdown(f"<style>div.st-key-cat_{state.category} button {{ background: #114B87; color: #FFFFFF; "
                f"border-color: #114B87; }}</style>", unsafe_allow_html=True)

    guest = {
        "allergy": state.allergy or (member["allergy"] if member is not None else ""),
        "vegetarian": state.vegetarian or (bool(member["vegetarian"]) if member is not None else False),
    }
    dishes = store.menu[store.menu.category == state.category]
    for start in range(0, len(dishes), DISHES_PER_ROW):
        row = dishes.iloc[start:start + DISHES_PER_ROW].itertuples()
        for column, dish in zip(st.columns(DISHES_PER_ROW), row, strict=False):  # the last row can be shorter
            safe = store.safe_for(dish.item_id, guest)
            label = f"{dish.name}  \n{money(dish.price)}" + ("" if safe else "  \n⚠️ not for this guest")
            if column.button(label, key=f"dish_{dish.item_id}", width="stretch", disabled=not safe):
                add_to_order(dish.item_id)
                st.rerun()


if "order_ref" not in state:
    new_order()
for key, value in NEW_ORDER_DEFAULTS.items():  # widget values are dropped while their expander is closed
    state.setdefault(key, value)
state.setdefault("category", "breakfast" if ctx.daypart == "breakfast" else "starter")

current_member = store.member(state.member_id or None)
ticket_column, menu_column = st.columns([1.15, 3], gap="small")
with ticket_column, st.container(key="ticket"):
    render_ticket(current_member)
with menu_column:
    if state.choice is not None and state.choice.picks:
        render_recommendations(current_member)
    render_menu(current_member)
