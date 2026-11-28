"""Streamlit helpers shared by the app: cached data, money format, and the sidebar settings."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import streamlit as st

from agent.context import CONDITIONS, WEEKDAYS, Context, live_context, simulated_context
from agent.data import Store, load_store
from agent.llm import llm_available


@st.cache_resource
def get_store() -> Store:
    return load_store()


def refresh_data() -> None:
    """Reload the data after an order is sent, so the next recommendations include it."""
    get_store.clear()


def money(amount: float) -> str:
    return f"${amount:,.2f}"


@dataclass
class Settings:
    ctx: Context
    use_llm: bool


def sidebar_settings() -> Settings:
    state = st.session_state
    with st.sidebar:
        st.subheader("🌦️ Time & weather")
        mode = st.radio("Context", ["Live", "Simulate"], horizontal=True, key="ctx_mode",
                        help="Live: real clock and current Beirut weather (Open-Meteo). Simulate: choose any situation.")
        if mode == "Live":
            ctx = live_context()
            if ctx.source == "fallback":
                st.caption("⚠️ Weather service unreachable, using Beirut's monthly average.")
        else:
            state.setdefault("sim_day", WEEKDAYS[datetime.now().weekday()])
            state.setdefault("sim_hour", 20)
            state.setdefault("sim_temp", 12)
            state.setdefault("sim_sky", "rain")
            weekday = st.selectbox("Day", WEEKDAYS, key="sim_day")
            hour = st.slider("Hour", 8, 23, key="sim_hour")
            temp = st.slider("Temperature (°C)", 0, 42, key="sim_temp")
            condition = st.selectbox("Sky", CONDITIONS, key="sim_sky")
            ctx = simulated_context(hour, temp, condition, weekday)
        st.caption(ctx.label)

        st.subheader("🤖 AI")
        has_key = llm_available()
        state.setdefault("use_llm", has_key)
        use_llm = st.toggle("LLM chooses and explains the dishes", key="use_llm", disabled=not has_key,
                            help="Needs GROQ_API_KEY or GEMINI_API_KEY in .env. Off: the machine-learning choice is used.")
        st.caption("Menu, members and orders are synthetic. The weather is real Beirut data from Open-Meteo.")
    return Settings(ctx, bool(use_llm and has_key))
