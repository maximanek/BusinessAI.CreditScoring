from streamlit.testing.v1 import AppTest

from creditscoring.models import DEFAULT_THRESHOLD


def test_fairness_page_runs_with_and_without_mitigation():
    at = AppTest.from_file("../app/pages/3_Fairness.py", default_timeout=300).run()
    assert not at.exception
    assert at.slider(key="threshold").value == DEFAULT_THRESHOLD
    at.radio(key="approach").set_value("lightgbm").run()
    at.radio(key="attribute").set_value("age_group").run()
    at.slider(key="threshold").set_value(0.3).run()
    assert not at.exception
    at.toggle(key="mitigate").set_value(True).run()
    assert not at.exception
    # The mitigated model is compared with its logreg base, not with the selected LightGBM.
    headers = [h.value for h in at.subheader]
    assert "Regresja logistyczna + Fairlearn" in headers
    assert "LightGBM" not in headers
    at.toggle(key="mitigate").set_value(False).run()
    at.radio(key="approach").set_value("rules").run()
    at.radio(key="attribute").set_value("sex").run()
    assert not at.exception
