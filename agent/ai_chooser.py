"""Generative step of the recommendation: the LLM chooses the final dishes from the evidence.

1. agent/recommender.py scores the menu and keeps the best safe candidates, each with its evidence.
2. agent/rag.py retrieves the matching rules from the waiter's food-pairing guide.
3. The LLM picks the dishes that make sense together with what the table already ordered,
   and explains each pick using only its evidence.
4. The answer is checked: ids must come from the candidate list (so every pick is safe and real),
   one dish per category, and every reason and the waiter's sentence pass agent/check.py.
   Anything that fails is corrected; an unusable answer falls back to the machine-learning choice.

The prompt contains no name, phone, member id or allergy: unsafe dishes are removed before this step.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace

from agent import check, llm, rag
from agent.context import Context
from agent.data import Store
from agent.recommender import DAYPART_WORD, DishPick, Table, ml_top

SYSTEM = (
    "You are an experienced waiter in a casual restaurant in Beirut. You recommend food like a real waiter: "
    "dishes must make sense together with what the guests already ordered and the time of day. "
    "Use ONLY the candidates and the evidence you are given; never invent dishes, numbers, awards or facts. "
    "Answer with JSON only."
)
JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class AiChoice:
    picks: list[DishPick]
    line: str  # one sentence the waiter can say
    chosen_by: str  # "Groq", "Gemini" or "machine learning"
    issues: list[str] = field(default_factory=list)  # what the check corrected
    prompt: str = ""
    sources: list[str] = field(default_factory=list)  # pairing-guide sections given to the LLM


def template_line(picks: list[DishPick]) -> str:
    names = [p.name for p in picks[:3]]
    if not names:
        return ""
    if len(names) == 1:
        return f"Today I'd recommend the {names[0]}."
    return "Today I'd recommend the " + ", the ".join(names[:-1]) + " and the " + names[-1] + "."


def build_prompt(store: Store, ctx: Context, table: Table, candidates: list[DishPick], k: int) -> tuple[str, list[str]]:
    ordered = [store.name(i) for i in table.cart]
    query = " ".join(ordered + [c.category for c in candidates[:6]]) + f" {ctx.daypart} {ctx.temp_band} {ctx.condition}"
    hits = rag.retrieve(query + " drinks with food balance of the order", k=4)
    guide = "\n".join(f"- {chunk.heading}: {chunk.text}" for chunk, _ in hits)
    candidate_lines = "\n".join(
        f"{c.item_id} | {c.name} | {c.category} | ${c.price:g} | evidence: {'; '.join(c.evidence)}" for c in candidates
    )
    guest = "a returning member (the evidence includes their own history)" if table.member_id else "a walk-in guest"
    prompt = (
        f"Situation: table of {table.guests}, {DAYPART_WORD.get(ctx.daypart, ctx.daypart)}, "
        f"{ctx.temp_c:.0f}°C {ctx.temp_band}, {ctx.condition}. Guest: {guest}.\n"
        f"Already ordered: {', '.join(ordered) if ordered else 'nothing yet'}.\n"
        f"Guest said: {', '.join(sorted(table.preferences)) if table.preferences else 'nothing special'}.\n\n"
        f"Waiter's food-pairing guide:\n{guide}\n\n"
        f"Candidates (all are safe for this guest), learned from the restaurant's order history:\n{candidate_lines}\n\n"
        f"Choose the {k} candidates that make the most sense for this table right now, together with what is already "
        f"ordered (follow the pairing guide: e.g. no coffee with a burger, no second main for the same guest). "
        f"Mix different kinds of dishes, like a real waiter completing the meal (for example a side, a drink and a "
        f"dessert): at most 2 drinks, at most 1 per category otherwise. Prefer strong evidence. "
        f"For each pick write one reason (max 15 words) in your own words, based only on its evidence. "
        f"Then write one friendly sentence (max 30 words) the waiter can say, naming the dishes, with no numbers or names.\n"
        f'Return only JSON: {{"picks": [{{"id": "R02", "why": "..."}}], "line": "..."}}'
    )
    return prompt, [chunk.label for chunk, _ in hits]


def _parse(text: str) -> dict | None:
    match = JSON_BLOCK.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        data["picks"] = [(str(p["id"]).strip(), str(p.get("why", "")).strip()) for p in data["picks"]]
    except (ValueError, KeyError, TypeError):
        return None
    return data


def _keep_valid_ids(picks: list[tuple[str, str]], candidates: list[DishPick], guests: int,
                    issues: list[str]) -> list[tuple[DishPick, str]]:
    """Only candidate ids, no duplicates, one per category (two drinks; two mains or starters for 4+ guests)."""
    by_id = {c.item_id: c for c in candidates}
    chosen, per_group = [], {}
    for item_id, why in picks:
        if item_id not in by_id:
            issues.append(f"'{item_id}' is not one of the candidates - ignored")
            continue
        candidate = by_id[item_id]
        if any(c.item_id == item_id for c, _ in chosen):
            continue
        group = "drink" if candidate.category in ("drink", "coffee") else candidate.category
        limit = 2 if group == "drink" or (group in ("main", "starter") and guests >= 4) else 1
        if per_group.get(group, 0) >= limit:
            issues.append(f"{candidate.name} skipped: already a {candidate.category} in the picks")
            continue
        per_group[group] = per_group.get(group, 0) + 1
        chosen.append((candidate, why))
    return chosen


def _checked_reason(candidate: DishPick, why: str, ctx: Context, table: Table, ordered: list[str],
                    menu_names: list[str]) -> check.CheckResult:
    evidence = " ".join(candidate.evidence)
    facts = check.make_facts(
        numbers=check.NUMBER.findall(evidence) + [candidate.price, round(ctx.temp_c), table.guests],
        dishes=[candidate.name],
        max_words=20,
        context_dishes=ordered + [n for n in menu_names if n.lower() in evidence.lower()],
        require_dish=False,
    )
    return check.validate(why, facts, menu_names) if why else check.CheckResult(False, ["empty reason"])


def choose(store: Store, ctx: Context, table: Table, candidates: list[DishPick], use_llm: bool, k: int = 4) -> AiChoice:
    fallback = ml_top(candidates, k)
    if not use_llm or not candidates:
        return AiChoice(fallback, template_line(fallback), "machine learning")

    prompt, sources = build_prompt(store, ctx, table, candidates, k)
    answer = llm.ask(prompt, SYSTEM)
    if answer is None:
        return AiChoice(fallback, template_line(fallback), "machine learning", ["no AI provider answered"], prompt, sources)
    text, provider = answer

    data = _parse(text)
    if data is None:
        check.log_failure("ai_choice", provider, text, ["answer is not valid JSON"])
        return AiChoice(fallback, template_line(fallback), "machine learning", ["AI answer was not valid JSON"], prompt, sources)

    issues: list[str] = []
    chosen = _keep_valid_ids(data["picks"], candidates, table.guests, issues)
    if len(chosen) < 2:
        check.log_failure("ai_choice", provider, text, issues or ["fewer than 2 valid picks"])
        return AiChoice(fallback, template_line(fallback), "machine learning", issues or ["too few valid picks"],
                        prompt, sources)

    ordered = [store.name(i) for i in table.cart]
    menu_names = list(store.menu.name)
    picks = []
    for candidate, why in chosen[:5]:
        verdict = _checked_reason(candidate, why, ctx, table, ordered, menu_names)
        if verdict.ok:
            picks.append(replace(candidate, reasons=[why]))
        else:
            issues.append(f"reason for {candidate.name} rejected ({'; '.join(verdict.issues)}) - evidence shown instead")
            picks.append(candidate)

    line = str(data.get("line", "")).strip()
    line_facts = check.make_facts([table.guests, round(ctx.temp_c)], [p.name for p in picks], max_words=35,
                                  context_dishes=ordered)
    verdict = check.validate(line, line_facts, menu_names) if line else check.CheckResult(False, ["no sentence"])
    if not verdict.ok:
        issues.append(f"sentence rejected ({'; '.join(verdict.issues)}) - template used")
        line = template_line(picks)

    if issues:
        check.log_failure("ai_choice", provider, text, issues)
    return AiChoice(picks, line, provider, issues, prompt, sources)
