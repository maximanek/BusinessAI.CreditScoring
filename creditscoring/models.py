"""Load trained models and predict P(default)."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from creditscoring.data import FEATURES

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_NAMES = {"logreg": "Regresja logistyczna", "lightgbm": "LightGBM"}

# ADR-003: approving a defaulter costs 5, rejecting a good client costs 1.
COST_FALSE_APPROVE = 5
COST_FALSE_REJECT = 1
DEFAULT_THRESHOLD = COST_FALSE_REJECT / (COST_FALSE_REJECT + COST_FALSE_APPROVE)


def load_models(models_dir: Path = MODELS_DIR) -> dict:
    """Return {name: fitted estimator}; trains on the fly if artifacts are missing."""
    if not all((models_dir / f"{name}.joblib").exists() for name in MODEL_NAMES):
        from creditscoring.train import train

        train(models_dir=models_dir)
    return {name: joblib.load(models_dir / f"{name}.joblib") for name in MODEL_NAMES}


def predict_default_proba(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[FEATURES])[:, 1]
