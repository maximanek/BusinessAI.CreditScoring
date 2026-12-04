import io
from pathlib import Path

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from creditscoring.models import load_models

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample_applications.csv"


@pytest.fixture(scope="module", autouse=True)
def models_on_disk():
    load_models()  # pages load the default models/ dir; trains it once if missing (CI)


def page(name: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app" / "pages" / name), default_timeout=120)
    return at.run()


def test_wniosek_presets():
    at = page("1_Wniosek.py")
    assert not at.exception
    assert [s.value for s in at.success] == ["Decyzja: **udzielić kredytu**"] * 2
    at.selectbox(key="preset").set_value("Przykładowy ryzykowny klient").run()
    assert not at.exception
    assert [e.value for e in at.error] == ["Decyzja: **odmówić**"] * 2
    assert any("Opóźnienia" in m.value for m in at.markdown)


def upload(monkeypatch, data: bytes):
    monkeypatch.setattr(streamlit, "file_uploader", lambda *a, **k: io.BytesIO(data))


def test_wsad_scores_sample_file(monkeypatch):
    upload(monkeypatch, SAMPLE.read_bytes())
    at = page("4_Wsad.py")
    assert not at.exception
    assert not at.error
    result = at.dataframe[0].value
    assert len(result) == 20
    assert result["Główne powody (model)"].str.len().gt(0).all()


def test_wsad_shows_polish_error_for_bad_file(monkeypatch):
    upload(monkeypatch, b"ID,LIMIT_BAL\n1,1000\n")
    at = page("4_Wsad.py")
    assert not at.exception
    assert "Brak wymaganych kolumn" in at.error[0].value


def test_wsad_rejects_row_with_extra_field(monkeypatch):
    header, first, *rest = SAMPLE.read_text().splitlines()
    upload(monkeypatch, "\n".join([header, first + ",5", *rest]).encode())
    at = page("4_Wsad.py")
    assert not at.exception
    assert "liczba pól" in at.error[0].value
