"""Per-application explanations: feature contributions and Polish client-language reasons.

Contributions are on the model's log-odds scale: SHAP (TreeExplainer) for LightGBM, exact
coef × standardized value for logistic regression. Positive = raises the risk of default.
"""

import warnings
from functools import cache

import numpy as np
import pandas as pd
import shap

from creditscoring.data import BILL_AMTS, FEATURES, PAY_AMTS, PAY_STATUS

# Monthly fields are summed into one group each, so the top reasons are not six similar months.
GROUPS = {
    "delays": [*PAY_STATUS, "max_delay", "months_delayed"],
    "payments": [*PAY_AMTS, "pay_ratio"],
    "bills": BILL_AMTS,
    "utilization": ["utilization"],
    "limit": ["LIMIT_BAL"],
}
GROUP_LABELS = {
    "delays": "Terminowość spłat",
    "payments": "Wpłaty na kartę",
    "bills": "Rachunki na karcie",
    "utilization": "Wykorzystanie limitu",
    "limit": "Limit kredytowy",
}
# Per group: is the value unfavourable, then sentences. A specific sentence is used only when
# the value agrees with it (e.g. "low payments" only if payments really are below the bills),
# otherwise the neutral one, because SHAP signs alone can contradict the data.
# (is_bad(row), raises+bad, lowers+good, raises neutral, lowers neutral)
_SENTENCES = {
    "delays": (
        lambda r: r["max_delay"] >= 1,
        "Opóźnienia w spłatach w ostatnich miesiącach podniosły ocenę ryzyka",
        "Terminowe spłaty w ostatnich miesiącach obniżyły ocenę ryzyka",
        "Historia spłat z ostatnich miesięcy podniosła ocenę ryzyka",
        "Historia spłat z ostatnich miesięcy obniżyła ocenę ryzyka",
    ),
    "payments": (
        lambda r: r["pay_ratio"] < 0.99,
        "Niskie wpłaty w stosunku do rachunków podniosły ocenę ryzyka",
        "Regularne spłaty całego rachunku obniżyły ocenę ryzyka",
        "Wysokość wpłat na kartę w ostatnich miesiącach podniosła ocenę ryzyka",
        "Wysokość wpłat na kartę w ostatnich miesiącach obniżyła ocenę ryzyka",
    ),
    # Bill size has no clear good/bad side, so both pairs are neutral.
    "bills": (
        lambda r: False,
        *[
            "Wysokość rachunków na karcie w ostatnich miesiącach podniosła ocenę ryzyka",
            "Wysokość rachunków na karcie w ostatnich miesiącach obniżyła ocenę ryzyka",
        ]
        * 2,
    ),
    "utilization": (
        lambda r: r["utilization"] >= 0.5,
        "Wysokie wykorzystanie limitu karty podniosło ocenę ryzyka",
        "Niskie wykorzystanie limitu karty obniżyło ocenę ryzyka",
        "Wykorzystanie limitu karty podniosło ocenę ryzyka",
        "Wykorzystanie limitu karty obniżyło ocenę ryzyka",
    ),
    "limit": (
        lambda r: r["LIMIT_BAL"] < 100_000,
        "Niski limit kredytowy podniósł ocenę ryzyka",
        "Wysoki limit kredytowy obniżył ocenę ryzyka",
        "Wysokość limitu kredytowego podniosła ocenę ryzyka",
        "Wysokość limitu kredytowego obniżyła ocenę ryzyka",
    ),
}
_FEATURE_GROUP = {f: g for g, feats in GROUPS.items() for f in feats}
assert set(_FEATURE_GROUP) == set(FEATURES)


@cache
def _tree_explainer(model) -> shap.TreeExplainer:
    return shap.TreeExplainer(model)


def contributions(model_name: str, model, df: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contributions to log-odds of default, one row per application."""
    X = df[FEATURES]
    if model_name == "lightgbm":
        with warnings.catch_warnings():  # shap notes its LightGBM output format changed
            warnings.simplefilter("ignore", UserWarning)
            values = np.asarray(_tree_explainer(model).shap_values(X))
        if values.ndim == 3:  # some shap versions return one array per class
            values = values[..., 1] if values.shape[-1] == 2 else values[1]
    elif model_name == "logreg":
        values = model[:-1].transform(X) * model[-1].coef_[0]
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return pd.DataFrame(values, index=df.index, columns=FEATURES)


def _sentence(group: str, raises: bool, row: pd.Series) -> str:
    is_bad, bad_up, good_down, up, down = _SENTENCES[group]
    if raises:
        return bad_up if is_bad(row) else up
    return down if is_bad(row) else good_down


def batch_reasons(model_name: str, model, df: pd.DataFrame, k: int = 3) -> list[list[dict]]:
    """Top-k grouped reasons per row of an `add_features` DataFrame, strongest first."""
    grouped = contributions(model_name, model, df).T.groupby(_FEATURE_GROUP).sum().T
    result = []
    for (_, contrib), (_, row) in zip(grouped.iterrows(), df.iterrows(), strict=True):
        top = contrib.abs().sort_values(ascending=False).index[:k]
        result.append(
            [
                {
                    "feature": g,
                    "label": GROUP_LABELS[g],
                    "contribution": float(contrib[g]),
                    "direction": "raises" if contrib[g] > 0 else "lowers",
                    "text": _sentence(g, contrib[g] > 0, row),
                }
                for g in top
            ]
        )
    return result


def top_reasons(model_name: str, model, row_df: pd.DataFrame, k: int = 3) -> list[dict]:
    """Top-k reasons for a one-row `add_features` DataFrame."""
    return batch_reasons(model_name, model, row_df.head(1), k)[0]
