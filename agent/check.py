"""Fact check for every text the LLM writes (the course's CHECK method, automated).

Claims          every number and dish name in the text is extracted
Hunt the source each one must appear in the evidence the model was given
Evidence        numbers must match exactly
Cross-check     no unverifiable claims ("award", "study", "best in Beirut", fake urgency)
Keep sign-off   a text that fails is not shown: the caller uses a safe alternative and the failure is logged
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from agent.data import DATA_DIR

CHECK_LOG = DATA_DIR / "check_log.csv"

BANNED_CLAIMS = [
    r"\bstud(y|ies)\b", r"\bresearch\b", r"\baward", r"\bguarantee", r"\bproven\b", r"#\s?1\b", r"\bnumber one\b",
    r"\bbest in (beirut|lebanon|town|the world)\b", r"\bscientific", r"\bclinically\b", r"\bdoctor", r"\bcures?\b",
    r"\blimited time only\b", r"\blast chance\b", r"\bonly today\b", r"\bfor free\b",
    r"\bfree (dessert|drink|meal|coffee)\b",
]
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
REFUSALS = [r"\bi['’]?m sorry", r"\bi can['’]?t\b", r"\bi cannot\b", r"\bas an ai\b", r"\bi am unable\b", r"\bi['’]?m unable\b"]


def base_name(name: str) -> str:
    """'Ice Cream (3 scoops)' -> 'ice cream', the way people write it."""
    return re.sub(r"\s*\(.*?\)", "", name).strip().lower()


def _norm(value: float | str) -> str:
    number = float(str(value).replace(",", "."))
    return str(int(number)) if number == int(number) else f"{number:.2f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class Facts:
    """What a text is allowed to say."""

    numbers: frozenset[str]
    dishes: frozenset[str]  # dishes the text is about (base names, lower case)
    context_dishes: frozenset[str] = frozenset()  # may be mentioned too, e.g. dishes already ordered
    max_words: int = 40
    require_dish: bool = True  # the text must name at least one of `dishes`


@dataclass
class CheckResult:
    ok: bool
    issues: list[str] = field(default_factory=list)


def make_facts(numbers: list, dishes: list[str], max_words: int = 40, context_dishes: list[str] | None = None,
               require_dish: bool = True) -> Facts:
    allowed = {_norm(n) for n in numbers} | {_norm(n) for dish in dishes for n in NUMBER.findall(dish)}
    return Facts(
        numbers=frozenset(allowed),
        dishes=frozenset(base_name(d) for d in dishes),
        context_dishes=frozenset(base_name(d) for d in context_dishes or []),
        max_words=max_words,
        require_dish=require_dish,
    )


def validate(text: str, facts: Facts, menu_names: list[str]) -> CheckResult:
    if not text.strip():
        return CheckResult(False, ["empty text"])
    lower = text.lower()
    if any(re.search(pattern, lower) for pattern in REFUSALS):
        return CheckResult(False, ["the model refused or answered off-topic"])

    issues = [f"number '{raw}' is not in the evidence" for raw in NUMBER.findall(text) if _norm(raw) not in facts.numbers]
    for name in menu_names:
        base = base_name(name)
        allowed = facts.dishes | facts.context_dishes
        if base in lower and base not in allowed and not any(base in dish for dish in facts.dishes):
            issues.append(f"mentions '{name}', which is not one of the dishes it is about")
    if facts.require_dish and facts.dishes and not any(dish in lower for dish in facts.dishes):
        issues.append("does not name the dish")
    for pattern in BANNED_CLAIMS:
        match = re.search(pattern, lower)
        if match:
            issues.append(f"unverifiable claim or pressure: '{match.group(0)}'")
    words = len(text.split())
    if words > facts.max_words:
        issues.append(f"too long ({words} words, max {facts.max_words})")
    return CheckResult(not issues, issues)


def log_failure(kind: str, provider: str, text: str, issues: list[str]) -> None:
    """Keep a record of every rejected AI text (data/check_log.csv)."""
    row = pd.DataFrame(
        [[datetime.now().isoformat(timespec="seconds"), kind, provider, text, " | ".join(issues)]],
        columns=["timestamp", "kind", "provider", "text", "issues"],
    )
    row.to_csv(CHECK_LOG, mode="a", header=not CHECK_LOG.exists(), index=False)
