import pandas as pd
import pytest

from creditscoring.data import BILL_AMTS, PAY_AMTS, PAY_STATUS, load_data
from creditscoring.train import train


@pytest.fixture(scope="session")
def data():
    return load_data()


@pytest.fixture(scope="session")
def trained(data, tmp_path_factory):
    """Models trained on a 10k sample (keeps the suite fast); returns (models_dir, metadata)."""
    models_dir = tmp_path_factory.mktemp("models")
    return models_dir, train(data.sample(n=10_000, random_state=42), models_dir=models_dir)


@pytest.fixture
def make_applicant():
    """Raw one-row application, as the UI form builds it; a clean payer by default."""

    def make(limit=200_000, pay=-1, bill=20_000, paid=20_000, **overrides):
        row = {"LIMIT_BAL": limit, "SEX": 2, "AGE": 30}
        row |= {c: pay for c in PAY_STATUS} | {c: bill for c in BILL_AMTS}
        row |= {c: paid for c in PAY_AMTS} | overrides
        return pd.DataFrame([row])

    return make
