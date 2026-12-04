import pytest

from creditscoring.data import (
    AGE_GROUPS,
    FEATURES,
    SENSITIVE,
    TARGET,
    add_features,
    train_test_split_data,
)


def test_no_sensitive_attribute_is_a_feature():
    forbidden = {"SEX", "AGE", "EDUCATION", "MARRIAGE", "ID", TARGET, *SENSITIVE}
    assert not forbidden & set(FEATURES)


def test_add_features_on_one_raw_row(make_applicant):
    row = add_features(make_applicant(limit=50_000, PAY_1=3, PAY_2=1, BILL_AMT1=45_000))
    assert row[FEATURES].notna().all(axis=None)
    assert row.loc[0, "utilization"] == pytest.approx(0.9)
    assert row.loc[0, "max_delay"] == 3
    assert row.loc[0, "months_delayed"] == 2
    assert row.loc[0, "sex"] == "Kobieta"
    assert row.loc[0, "age_group"] == "25–34"


def test_add_features_rejects_bad_input(make_applicant):
    with pytest.raises(ValueError, match="PAY_AMT6"):
        add_features(make_applicant().drop(columns="PAY_AMT6"))
    with pytest.raises(ValueError, match="LIMIT_BAL"):
        add_features(make_applicant(limit="dużo"))
    with pytest.raises(ValueError, match="LIMIT_BAL"):
        add_features(make_applicant(limit="inf"))


def test_load_data_and_split(data):
    assert len(data) == 30_000
    assert data[SENSITIVE].notna().all(axis=None)
    assert set(data["age_group"].unique()) == set(AGE_GROUPS)
    train, test = train_test_split_data(data)
    assert (len(train), len(test)) == (22_500, 7_500)
    assert train[TARGET].mean() == pytest.approx(test[TARGET].mean(), abs=0.002)
