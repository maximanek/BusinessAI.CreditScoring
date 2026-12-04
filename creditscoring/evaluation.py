"""Compare expert rules with the ML models: AUC, errors, cost of errors (ADR-003).

Positive class = default = reject. Rules keep their own fixed decision (approve only if no
rule fails); models approve when P(default) < threshold.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score, roc_curve

from creditscoring.data import TARGET
from creditscoring.models import (
    COST_FALSE_APPROVE,
    COST_FALSE_REJECT,
    DEFAULT_THRESHOLD,
    MODEL_NAMES,
    predict_default_proba,
)
from creditscoring.rules import apply_rules, rules_score

APPROACHES = {"rules": "Reguły eksperckie", **MODEL_NAMES}
ACTUAL = ["Spłacił", "Nie spłacił"]
DECISION = ["Udzielono", "Odmówiono"]


def predict(df: pd.DataFrame, models: dict) -> dict[str, np.ndarray]:
    """Risk score per approach (rules: weighted share of failed rules, models: P(default))."""
    scores = {"rules": rules_score(df).to_numpy()}
    return scores | {name: predict_default_proba(m, df) for name, m in models.items()}


def approvals(df: pd.DataFrame, scores: dict, threshold: float) -> dict[str, np.ndarray]:
    return {
        name: apply_rules(df)["approve"].to_numpy() if name == "rules" else score < threshold
        for name, score in scores.items()
    }


def confusion(y, approve) -> pd.DataFrame:
    """Counts: rows actual (Spłacił / Nie spłacił), columns decision (Udzielono / Odmówiono)."""
    y, approve = np.asarray(y, dtype=bool), np.asarray(approve, dtype=bool)
    counts = [
        [(~y & approve).sum(), (~y & ~approve).sum()],
        [(y & approve).sum(), (y & ~approve).sum()],
    ]
    return pd.DataFrame(counts, index=ACTUAL, columns=DECISION)


def metrics(
    y,
    score,
    approve,
    cost_false_approve: float = COST_FALSE_APPROVE,
    cost_false_reject: float = COST_FALSE_REJECT,
) -> dict:
    y, approve = np.asarray(y, dtype=bool), np.asarray(approve, dtype=bool)
    auc = roc_auc_score(y, score)
    false_approve = int((y & approve).sum())
    false_reject = int((~y & ~approve).sum())
    cost = false_approve * cost_false_approve + false_reject * cost_false_reject
    return {
        "AUC": auc,
        "Gini": 2 * auc - 1,
        "Precyzja": precision_score(y, ~approve, zero_division=0),
        "Czułość": recall_score(y, ~approve, zero_division=0),
        "Odsetek akceptacji": approve.mean(),
        "Błędne akceptacje": false_approve,
        "Błędne odmowy": false_reject,
        "Koszt błędów": cost,
        "Koszt na 1 000 wniosków": 1000 * cost / len(y),
    }


def compare(
    df: pd.DataFrame,
    scores: dict,
    threshold: float = DEFAULT_THRESHOLD,
    cost_false_approve: float = COST_FALSE_APPROVE,
    cost_false_reject: float = COST_FALSE_REJECT,
) -> pd.DataFrame:
    """One row per approach (indexed by Polish label); `scores` from `predict`."""
    approve = approvals(df, scores, threshold)
    rows = {
        APPROACHES[name]: metrics(
            df[TARGET], score, approve[name], cost_false_approve, cost_false_reject
        )
        for name, score in scores.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def confusions(df: pd.DataFrame, scores: dict, threshold: float) -> dict[str, pd.DataFrame]:
    approve = approvals(df, scores, threshold)
    return {APPROACHES[name]: confusion(df[TARGET], a) for name, a in approve.items()}


def roc_points(df: pd.DataFrame, scores: dict) -> dict[str, pd.DataFrame]:
    curves = {}
    for name, score in scores.items():
        fpr, tpr, _ = roc_curve(df[TARGET], score)
        curves[APPROACHES[name]] = pd.DataFrame({"fpr": fpr, "tpr": tpr})
    return curves


def _pl(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def summary(table: pd.DataFrame, threshold: float) -> str:
    """Plain-Polish conclusion: best model by AUC vs rules, in AUC points and cost of errors."""
    rules = table.loc[APPROACHES["rules"]]
    best = table.drop(index=APPROACHES["rules"])["AUC"].idxmax()
    model = table.loc[best]
    auc_diff = 100 * (model["AUC"] - rules["AUC"])
    auc_text = f"wyższe o {_pl(auc_diff, 1)}" if auc_diff > 0 else f"niższe o {_pl(-auc_diff, 1)}"
    rules_cost, model_cost = rules["Koszt na 1 000 wniosków"], model["Koszt na 1 000 wniosków"]
    change = 100 * (model_cost - rules_cost) / rules_cost if rules_cost else 0.0
    verb = "obniża" if change < 0 else "podnosi" if change > 0 else "nie zmienia"
    return (
        f"**{best}** ma AUC {auc_text} pkt proc. niż reguły eksperckie "
        f"({_pl(model['AUC'])} vs {_pl(rules['AUC'])}) i przy progu {_pl(threshold)} "
        f"{verb} koszt błędów" + (f" o {_pl(abs(change), 0)}%" if change else "") + " "
        f"({_pl(model_cost, 0)} vs {_pl(rules_cost, 0)} na 1 000 wniosków)."
    )
