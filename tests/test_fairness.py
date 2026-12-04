import json

import pandas as pd
import pytest

from creditscoring.data import TARGET, train_test_split_data
from creditscoring.fairness import (
    MITIGATION_ATTR,
    fairness_summary,
    group_report,
    load_mitigated,
    mitigated_default_proba,
)
from creditscoring.models import DEFAULT_THRESHOLD, load_models, predict_default_proba


@pytest.fixture
def toy():
    # Men: 3 of 4 approved; women: 1 of 4. Age split evenly approved.
    df = pd.DataFrame(
        {
            "sex": ["M"] * 4 + ["K"] * 4,
            "age_group": ["young", "old"] * 4,
            TARGET: [0, 0, 1, 0, 0, 0, 1, 1],
        }
    )
    approve = [1, 1, 0, 1, 1, 0, 0, 0]
    return df, approve


def test_group_report_on_toy(toy):
    df, approve = toy
    r = group_report(df, approve, "sex")
    assert r.loc["M"].to_dict() == pytest.approx(
        {"count": 4, "approval_rate": 0.75, "equal_opportunity": 1.0, "default_rate": 0.25}
    )
    assert r.loc["K"].to_dict() == pytest.approx(
        {"count": 4, "approval_rate": 0.25, "equal_opportunity": 0.5, "default_rate": 0.5}
    )


def test_fairness_summary_on_toy(toy):
    df, approve = toy
    s = fairness_summary(df, approve)
    assert s.loc["sex", "disparate_impact"] == pytest.approx(1 / 3)
    assert s.loc["sex", "dp_difference"] == pytest.approx(0.5)
    assert s.loc["sex", "eo_difference"] == pytest.approx(0.5)
    assert not s.loc["sex", "passes_80_rule"]
    assert s.loc["age_group", "disparate_impact"] == pytest.approx(1.0)
    assert s.loc["age_group", "passes_80_rule"]


def test_age_groups_keep_their_order(data):
    r = group_report(data.head(500), [1] * 500, "age_group")
    assert list(r.index) == list(data["age_group"].cat.categories)


def test_mitigated_model_is_fairer(trained, data):
    models_dir, _ = trained
    test = train_test_split_data(data)[1]
    p_before = predict_default_proba(load_models(models_dir)["logreg"], test)
    p_after = mitigated_default_proba(load_mitigated(models_dir), test)
    assert ((p_after >= 0) & (p_after <= 1)).all()
    di = {
        name: fairness_summary(test, p < DEFAULT_THRESHOLD).loc[MITIGATION_ATTR, "disparate_impact"]
        for name, p in [("before", p_before), ("after", p_after)]
    }
    assert di["after"] >= di["before"]
    metadata = json.loads((models_dir / "metadata.json").read_text())
    assert metadata["mitigated"]["attribute"] == MITIGATION_ATTR
    assert metadata["mitigated"]["test_auc"] > 0.65
