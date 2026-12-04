import pandas as pd
import streamlit as st

from creditscoring.data import PAY_STATUS, RAW_FEATURES, add_features, load_data
from creditscoring.explain import top_reasons
from creditscoring.models import DEFAULT_THRESHOLD, MODEL_NAMES, load_models, predict_default_proba
from creditscoring.rules import apply_rules

st.set_page_config(page_title="Wniosek", page_icon="📝", layout="wide")

# Real clients from the test split (never seen in training), picked for a clear demo.
PRESETS = {"Przykładowy dobry klient": 21259, "Przykładowy ryzykowny klient": 17807}
CUSTOM = "Własne dane"
MONTHS = ["Ostatni miesiąc", *(f"{i} mies. temu" for i in range(2, 7))]
PAY_LABELS = {
    -2: "brak użycia karty",
    -1: "spłata całości",
    0: "spłata minimalna",
    **{i: f"opóźnienie {i} mies." for i in range(1, 8)},
    8: "opóźnienie 8+ mies.",
}


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def preset_rows() -> dict:
    df = load_data().set_index("ID")
    df[PAY_STATUS] = df[PAY_STATUS].astype(int)  # selectbox options are ints
    return {name: df.loc[[i], RAW_FEATURES].to_dict("records")[0] for name, i in PRESETS.items()}


def fill_preset():
    if st.session_state.preset != CUSTOM:
        st.session_state.update(preset_rows()[st.session_state.preset])


def mark_custom():
    st.session_state.preset = CUSTOM


if "LIMIT_BAL" not in st.session_state:
    st.session_state.preset = next(iter(PRESETS))
    fill_preset()

st.title("Wniosek kredytowy")
st.selectbox("Dane wnioskodawcy", [*PRESETS, CUSTOM], key="preset", on_change=fill_preset)
st.number_input(
    "Limit kredytowy (NT$)", min_value=0.0, step=10_000.0, key="LIMIT_BAL", on_change=mark_custom
)
with st.expander("Historia ostatnich 6 miesięcy: status spłaty, rachunek, wpłata (NT$)"):
    for i, (col, month) in enumerate(zip(st.columns(6), MONTHS, strict=True), start=1):
        col.markdown(f"**{month}**")
        col.selectbox(
            "Status",
            PAY_LABELS,
            format_func=PAY_LABELS.get,
            key=f"PAY_{i}",
            on_change=mark_custom,
        )
        col.number_input("Rachunek", step=1000.0, key=f"BILL_AMT{i}", on_change=mark_custom)
        col.number_input(
            "Wpłata", min_value=0.0, step=1000.0, key=f"PAY_AMT{i}", on_change=mark_custom
        )

app = add_features(pd.DataFrame([{c: st.session_state[c] for c in RAW_FEATURES}]))
models = get_models()

st.divider()
rules_col, model_col = st.columns(2)
with rules_col:
    st.subheader("Reguły eksperckie")
    rules = apply_rules(app).iloc[0]
    if rules.approve:
        st.success("Decyzja: **udzielić kredytu**")
        st.write("Wszystkie reguły spełnione.")
    else:
        st.error("Decyzja: **odmówić**")
        for reason in rules.reasons:
            st.markdown(f"- {reason}")

with model_col:
    st.subheader("Model ML")
    name = st.radio(
        "Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get, horizontal=True, index=1
    )
    p_default = predict_default_proba(models[name], app)[0]
    if p_default < DEFAULT_THRESHOLD:
        st.success("Decyzja: **udzielić kredytu**")
    else:
        st.error("Decyzja: **odmówić**")
    st.metric("Prawdopodobieństwo spłaty", f"{1 - p_default:.1%}")
    st.caption(f"Odmowa, gdy prawdopodobieństwo spłaty < {1 - DEFAULT_THRESHOLD:.1%}.")
    st.markdown("**Główne powody:**")
    for r in top_reasons(name, models[name], app):
        st.markdown(f"- {'🔺' if r['direction'] == 'raises' else '🔻'} {r['text']}")
    st.caption(
        "🔺 podnosi, 🔻 obniża ryzyko. Wyjaśnienia (SHAP) są przybliżone: pokazują, "
        "co najbardziej wpłynęło na wynik modelu, a nie związek przyczynowy."
    )
