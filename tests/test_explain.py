import numpy as np
import pytest

from creditscoring.data import add_features
from creditscoring.explain import GROUPS, batch_reasons, contributions, top_reasons
from creditscoring.models import MODEL_NAMES, load_models


@pytest.fixture(scope="module")
def models(trained):
    return load_models(trained[0])


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_reasons_are_finite_polish_sentences(models, data, name):
    rows = data.head(20)
    assert np.isfinite(contributions(name, models[name], rows).to_numpy()).all()
    for reasons in batch_reasons(name, models[name], rows):
        assert len(reasons) == 3
        assert len({r["feature"] for r in reasons}) == 3
        for r in reasons:
            assert r["feature"] in GROUPS
            assert r["direction"] == ("raises" if r["contribution"] > 0 else "lowers")
            assert "ocenę ryzyka" in r["text"]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_top_reason_for_delayed_applicant_mentions_delays(models, make_applicant, name):
    row = add_features(make_applicant(pay=3, paid=0))
    top = top_reasons(name, models[name], row)[0]
    assert top["feature"] == "delays"
    assert top["direction"] == "raises"
    assert "Opóźnienia" in top["text"]


def test_sentences_do_not_contradict_values(models, make_applicant):
    # No bills at all: "low payments relative to bills" would be false whatever SHAP says.
    row = add_features(make_applicant(bill=0, paid=0))
    for name in MODEL_NAMES:
        for r in batch_reasons(name, models[name], row, k=5)[0]:
            assert "Niskie wpłaty" not in r["text"]
            assert "Opóźnienia" not in r["text"]
