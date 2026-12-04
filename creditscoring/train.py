"""Train the models and save them to models/. Run: python -m creditscoring.train"""

import json
from pathlib import Path

import joblib
import pandas as pd
from fairlearn.reductions import ErrorRate, ExponentiatedGradient, TruePositiveRateParity
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from creditscoring.data import FEATURES, TARGET, load_data, train_test_split_data
from creditscoring.fairness import MITIGATION_ATTR, mitigated_default_proba
from creditscoring.models import (
    COST_FALSE_APPROVE,
    COST_FALSE_REJECT,
    DEFAULT_THRESHOLD,
    MODELS_DIR,
    predict_default_proba,
)
from creditscoring.rules import rules_score


def build_models() -> dict:
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "lightgbm": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        ),
    }


def build_mitigated() -> ExponentiatedGradient:
    """ADR-005: logreg with equal TPR across groups, fit with the same 5:1 error costs."""
    return ExponentiatedGradient(
        build_models()["logreg"],
        TruePositiveRateParity(difference_bound=0.01),
        objective=ErrorRate(costs={"fp": COST_FALSE_REJECT, "fn": COST_FALSE_APPROVE}),
        sample_weight_name="logisticregression__sample_weight",
    )


def train(df: pd.DataFrame | None = None, models_dir: Path = MODELS_DIR) -> dict:
    """Fit on the train split, save models + metadata.json, return the metadata."""
    df = load_data() if df is None else df
    train_df, test_df = train_test_split_data(df)
    models_dir.mkdir(parents=True, exist_ok=True)
    auc = {}
    for name, model in build_models().items():
        model.fit(train_df[FEATURES], train_df[TARGET])
        auc[name] = roc_auc_score(test_df[TARGET], predict_default_proba(model, test_df))
        joblib.dump(model, models_dir / f"{name}.joblib")
    auc["rules"] = roc_auc_score(test_df[TARGET], rules_score(test_df))
    mitigated = build_mitigated()
    # ADR-003: the sensitive attribute is used only here, at training time, never to predict.
    mitigated.fit(
        train_df[FEATURES],
        train_df[TARGET],
        sensitive_features=train_df[MITIGATION_ATTR].astype(str),
    )
    joblib.dump(mitigated, models_dir / "mitigated.joblib")
    mitigated_auc = roc_auc_score(test_df[TARGET], mitigated_default_proba(mitigated, test_df))
    metadata = {
        "features": FEATURES,
        "threshold": DEFAULT_THRESHOLD,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "test_auc": {k: round(v, 4) for k, v in auc.items()},
        "mitigated": {"attribute": MITIGATION_ATTR, "test_auc": round(mitigated_auc, 4)},
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    print(json.dumps(train()["test_auc"], indent=2))
