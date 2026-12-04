import pytest

from creditscoring.data import train_test_split_data
from creditscoring.evaluation import (
    APPROACHES,
    compare,
    confusion,
    confusions,
    metrics,
    predict,
    roc_points,
    summary,
)
from creditscoring.models import load_models
from creditscoring.rules import apply_rules

# Hand-made: one false approval (index 2), one false rejection (index 1).
Y = [0, 0, 1, 1, 1]
APPROVE = [True, False, True, False, False]
SCORE = [0.1, 0.6, 0.4, 0.8, 0.9]


def test_confusion_counts():
    cm = confusion(Y, APPROVE)
    assert cm.loc["Spłacił"].tolist() == [1, 1]
    assert cm.loc["Nie spłacił"].tolist() == [1, 2]
    assert cm.columns.tolist() == ["Udzielono", "Odmówiono"]


def test_metrics_cost_and_rates():
    m = metrics(Y, SCORE, APPROVE, cost_false_approve=5, cost_false_reject=1)
    assert (m["Błędne akceptacje"], m["Błędne odmowy"]) == (1, 1)
    assert m["Koszt błędów"] == 6
    assert m["Koszt na 1 000 wniosków"] == pytest.approx(1200)
    assert m["Precyzja"] == pytest.approx(2 / 3)
    assert m["Czułość"] == pytest.approx(2 / 3)
    assert m["Odsetek akceptacji"] == pytest.approx(0.4)
    assert m["AUC"] == pytest.approx(5 / 6)
    assert m["Gini"] == pytest.approx(2 / 3)


def test_models_beat_rules_on_real_test_split(data):
    test = train_test_split_data(data)[1]
    scores = predict(test, load_models())
    table = compare(test, scores, threshold=1 / 6)
    assert table.index.tolist() == list(APPROACHES.values())
    rules = table.loc["Reguły eksperckie"]
    assert table.drop(index=rules.name)["AUC"].min() > rules["AUC"]
    assert rules["Odsetek akceptacji"] == pytest.approx(apply_rules(test)["approve"].mean())
    # A stricter threshold approves fewer clients; rules do not depend on it.
    strict = compare(test, scores, threshold=0.1)
    assert (strict["Odsetek akceptacji"] <= table["Odsetek akceptacji"]).all()
    assert strict.loc[rules.name].equals(rules)
    assert "AUC wyższe" in summary(table, 1 / 6)
    assert confusions(test, scores, 1 / 6)["LightGBM"].to_numpy().sum() == len(test)
    assert set(roc_points(test, scores)) == set(APPROACHES.values())
