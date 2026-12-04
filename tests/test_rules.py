from creditscoring.data import add_features
from creditscoring.rules import RULES, apply_rules, rules_score


def test_good_applicant_is_approved(make_applicant):
    df = add_features(make_applicant())
    result = apply_rules(df)
    assert result.loc[0, "approve"]
    assert result.loc[0, "reasons"] == []
    assert rules_score(df)[0] == 0


def test_bad_applicant_is_rejected_with_reasons(make_applicant):
    df = add_features(make_applicant(limit=20_000, pay=0, PAY_1=2, BILL_AMT1=19_500))
    result = apply_rules(df)
    assert not result.loc[0, "approve"]
    assert result.loc[0, "reasons"] == [r.reason for r in RULES]
    assert rules_score(df)[0] == 1


def test_only_delay_rule_fails(make_applicant):
    df = add_features(make_applicant(pay=0, PAY_4=2))
    reasons = apply_rules(df).loc[0, "reasons"]
    assert reasons == ["Opóźnienie w spłacie co najmniej 2 miesiące w ostatnim półroczu"]
    assert 0 < rules_score(df)[0] < 1
