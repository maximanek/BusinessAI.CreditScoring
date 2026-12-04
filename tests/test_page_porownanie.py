from streamlit.testing.v1 import AppTest


def test_porownanie_page_runs_and_reacts_to_inputs():
    at = AppTest.from_file("../app/pages/2_Porownanie.py", default_timeout=120).run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert len(at.table) == 3
    assert "Reguły eksperckie" in at.dataframe[0].value.index
    assert "AUC wyższe" in at.markdown[0].value

    at.sidebar.slider[0].set_value(0.3).run()
    at.sidebar.number_input[0].set_value(10.0).run()
    assert not at.exception
    assert "przy progu 0,30" in at.markdown[0].value
