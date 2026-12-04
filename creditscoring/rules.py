"""Expert rules baseline (ADR-004). Input: a DataFrame from `data.add_features` / `load_data`."""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Rule:
    id: str
    reason: str  # Polish, shown to the client when the rule fails
    weight: int  # importance in rules_score
    fails: Callable[[pd.DataFrame], pd.Series]


RULES = [
    Rule(
        "delay_2m",
        "Opóźnienie w spłacie co najmniej 2 miesiące w ostatnim półroczu",
        3,
        lambda df: df["max_delay"] >= 2,
    ),
    Rule(
        "current_delay",
        "Zaległość w spłacie w ostatnim miesiącu",
        2,
        lambda df: df["PAY_1"] >= 1,
    ),
    Rule(
        "high_utilization",
        "Wykorzystanie limitu karty powyżej 90%",
        1,
        lambda df: df["utilization"] > 0.9,
    ),
    Rule(
        "low_limit",
        "Niski limit kredytowy (poniżej 50 000 NT$), co wskazuje na niskie dochody",
        1,
        lambda df: df["LIMIT_BAL"] < 50_000,
    ),
]


def _failures(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({r.id: r.fails(df) for r in RULES}, index=df.index)


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Approve only if no rule fails; `reasons` lists the failed rules' Polish texts."""
    failed = _failures(df)
    reason = {r.id: r.reason for r in RULES}
    reasons = [[reason[rid] for rid in failed.columns[row]] for row in failed.to_numpy()]
    return pd.DataFrame({"approve": ~failed.any(axis=1), "reasons": reasons}, index=df.index)


def rules_score(df: pd.DataFrame) -> pd.Series:
    """Risk in 0..1: weighted share of failed rules, so rules get an AUC like the models."""
    weights = pd.Series({r.id: r.weight for r in RULES})
    return (_failures(df) * weights).sum(axis=1) / weights.sum()
