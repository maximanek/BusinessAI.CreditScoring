import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

from creditscoring.data import RAW_FEATURES, add_features
from creditscoring.explain import batch_reasons
from creditscoring.models import DEFAULT_THRESHOLD, MODEL_NAMES, load_models, predict_default_proba
from creditscoring.rules import apply_rules

st.set_page_config(page_title="Wsad", page_icon="📂", layout="wide")

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample_applications.csv"
MAX_ROWS = 5_000


@st.cache_resource
def get_models():
    return load_models()


def decision(approve) -> str:
    return "udzielić" if approve else "odmówić"


st.title("Wsad: ocena wielu wniosków z pliku CSV")
st.markdown(
    f"Plik CSV z kolumnami `{', '.join(RAW_FEATURES)}` (opcjonalnie `ID`). "
    "Płeć i wiek, jeśli są w pliku, nie wpływają na decyzję."
)
st.download_button(
    "Pobierz przykładowy plik (szablon)",
    SAMPLE.read_bytes(),
    file_name="przykladowe_wnioski.csv",
    mime="text/csv",
)
name = st.radio("Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get, horizontal=True, index=1)
upload = st.file_uploader("Wgraj plik CSV z wnioskami", type="csv")
if upload is None:
    st.stop()

try:
    # A row with an extra field (e.g. a decimal comma) would otherwise shift every value by one
    # column or be silently truncated, so make pandas' warning an error.
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.ParserWarning)
        raw = pd.read_csv(upload, index_col=False)
    if len(raw) > MAX_ROWS:
        st.warning(f"Plik ma {len(raw)} wierszy; oceniono pierwsze {MAX_ROWS}.")
        raw = raw.head(MAX_ROWS)
    if raw.empty:
        raise ValueError("Plik nie zawiera żadnych wniosków.")
    apps = add_features(raw)
except pd.errors.ParserWarning:
    st.error("Nie można odczytać pliku: liczba pól w wierszu nie zgadza się z nagłówkiem.")
    st.stop()
except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as e:
    st.error(f"Nie można odczytać pliku: {e}")
    st.stop()

model = get_models()[name]
p_default = predict_default_proba(model, apps)
result = pd.DataFrame(
    {
        "ID": apps["ID"] if "ID" in apps else range(1, len(apps) + 1),
        "Decyzja reguł": apply_rules(apps)["approve"].map(decision),
        "Decyzja modelu": [decision(p < DEFAULT_THRESHOLD) for p in p_default],
        "Prawdopodobieństwo spłaty [%]": ((1 - p_default) * 100).round(1),
        "Główne powody (model)": [
            "; ".join(r["text"] for r in reasons) for reasons in batch_reasons(name, model, apps)
        ],
    }
)
st.dataframe(result, hide_index=True)
st.download_button(
    "Pobierz wyniki (CSV)",
    result.to_csv(index=False).encode("utf-8-sig"),  # BOM so Excel shows Polish letters
    file_name="wyniki_wnioskow.csv",
    mime="text/csv",
)
