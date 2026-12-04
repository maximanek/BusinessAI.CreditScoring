"""Fairness audit per sex and age group, and the Fairlearn-mitigated model (ADR-003, ADR-005).

Favourable outcome is approval: models approve when P(default) < threshold, rules via
`apply_rules(...).approve`.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, count, selection_rate, true_positive_rate

from creditscoring.data import FEATURES, SENSITIVE, TARGET
from creditscoring.models import COST_FALSE_APPROVE, COST_FALSE_REJECT, MODELS_DIR

DI_THRESHOLD = 0.8  # 80% rule
# ADR-005: the largest disparity is across age groups, so the mitigation targets them.
MITIGATION_ATTR = "age_group"


def group_report(df: pd.DataFrame, approve, sensitive: str) -> pd.DataFrame:
    """Per group: count, approval rate, equal opportunity (approval among repaid), default rate."""
    repaid = (df[TARGET] == 0).astype(int)
    mf = MetricFrame(
        metrics={
            "count": count,
            "approval_rate": selection_rate,
            "equal_opportunity": true_positive_rate,
            "default_rate": lambda y_true, y_pred: 1 - np.mean(y_true),
        },
        y_true=repaid,
        y_pred=np.asarray(approve).astype(int),
        sensitive_features=df[sensitive],
    )
    report = mf.by_group
    if isinstance(df[sensitive].dtype, pd.CategoricalDtype):
        report = report.reindex([g for g in df[sensitive].cat.categories if g in report.index])
    return report.astype({"count": int})


def _ratio(s: pd.Series) -> float:
    return s.min() / s.max() if s.max() > 0 else float("nan")


def fairness_summary(df: pd.DataFrame, approve) -> pd.DataFrame:
    """Per sensitive attribute: demographic parity diff., disparate impact (+80% rule), EO diff."""
    rows = {}
    for attr in SENSITIVE:
        r = group_report(df, approve, attr)
        di = _ratio(r["approval_rate"])
        rows[attr] = {
            "dp_difference": r["approval_rate"].max() - r["approval_rate"].min(),
            "disparate_impact": di,
            "passes_80_rule": bool(di >= DI_THRESHOLD),
            "eo_difference": r["equal_opportunity"].max() - r["equal_opportunity"].min(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def mitigated_default_proba(model, df: pd.DataFrame) -> np.ndarray:
    """Deterministic P(default) of the ExponentiatedGradient mixture (its `predict` is random)."""
    p = sum(
        w * h.predict_proba(df[FEATURES])[:, 1]
        for w, h in zip(model.weights_, model.predictors_, strict=True)
        if w > 0
    )
    # Base models are fit with the 5:1 error costs, which moves their 0.5 point to
    # P(default) = 1/6; undo that reweighting so the threshold slider keeps its meaning.
    r = COST_FALSE_APPROVE / COST_FALSE_REJECT
    return p / (r - (r - 1) * p)


def load_mitigated(models_dir: Path = MODELS_DIR):
    """Return the mitigated model; trains everything on the fly if the artifact is missing."""
    path = models_dir / "mitigated.joblib"
    if not path.exists():
        from creditscoring.train import train

        train(models_dir=models_dir)
    return joblib.load(path)
