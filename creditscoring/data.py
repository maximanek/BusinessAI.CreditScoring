"""Load the Taiwan credit card dataset and derive model features and audit groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "credit_card_default.csv"

TARGET = "DEFAULT"
SENSITIVE = ["sex", "age_group"]

PAY_STATUS = [f"PAY_{i}" for i in range(1, 7)]
BILL_AMTS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMTS = [f"PAY_AMT{i}" for i in range(1, 7)]
# Columns an application (form row or CSV upload) must provide.
RAW_FEATURES = ["LIMIT_BAL", *PAY_STATUS, *BILL_AMTS, *PAY_AMTS]
ENGINEERED = ["utilization", "max_delay", "months_delayed", "pay_ratio"]
# ADR-003: SEX, AGE, EDUCATION, MARRIAGE are never model or rule inputs.
FEATURES = RAW_FEATURES + ENGINEERED

AGE_GROUPS = ["<25", "25–34", "35–49", "50+"]
SEX_LABELS = {1: "Mężczyzna", 2: "Kobieta"}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with engineered features and, if SEX/AGE are present, audit groups."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Brak wymaganych kolumn: {', '.join(missing)}")
    out = df.copy()
    out[RAW_FEATURES] = (
        out[RAW_FEATURES]
        .apply(pd.to_numeric, errors="coerce")
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)  # "inf" parses as a number but breaks the models
    )
    bad = [c for c in RAW_FEATURES if out[c].isna().any()]
    if bad:
        raise ValueError(f"Puste lub nieliczbowe wartości w kolumnach: {', '.join(bad)}")

    limit = out["LIMIT_BAL"].where(out["LIMIT_BAL"] > 0)
    out["utilization"] = (out["BILL_AMT1"] / limit).fillna(0).clip(0, 2)
    out["max_delay"] = out[PAY_STATUS].max(axis=1).clip(lower=0)
    out["months_delayed"] = (out[PAY_STATUS] >= 1).sum(axis=1)
    billed = out[BILL_AMTS].clip(lower=0).sum(axis=1)
    # Nothing billed means nothing owed, so count it as fully repaid.
    out["pay_ratio"] = (out[PAY_AMTS].sum(axis=1) / billed.where(billed > 0)).fillna(1).clip(0, 1)

    if "SEX" in out.columns:
        out["sex"] = out["SEX"].map(SEX_LABELS)
    if "AGE" in out.columns:
        out["age_group"] = pd.cut(
            pd.to_numeric(out["AGE"], errors="coerce"),
            bins=[0, 25, 35, 50, np.inf],
            right=False,
            labels=AGE_GROUPS,
        )
    return out


def load_data() -> pd.DataFrame:
    return add_features(pd.read_csv(DATA_PATH))


def train_test_split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 75/25 split, seed 42 (CLAUDE.md conventions)."""
    train, test = train_test_split(df, test_size=0.25, stratify=df[TARGET], random_state=42)
    return train, test
