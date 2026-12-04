import matplotlib.pyplot as plt
import streamlit as st

from creditscoring.data import load_data, train_test_split_data
from creditscoring.evaluation import compare, confusions, predict, roc_points, summary
from creditscoring.models import (
    COST_FALSE_APPROVE,
    COST_FALSE_REJECT,
    DEFAULT_THRESHOLD,
    load_models,
)

st.set_page_config(page_title="Porównanie", page_icon="📊", layout="wide")


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def get_test_scores():
    test = train_test_split_data(load_data())[1]
    return test, predict(test, get_models())


@st.cache_data
def get_results(threshold, cost_false_approve, cost_false_reject):
    test, scores = get_test_scores()
    table = compare(test, scores, threshold, cost_false_approve, cost_false_reject)
    return table, confusions(test, scores, threshold), roc_points(test, scores)


st.title("Porównanie: reguły eksperckie vs modele ML")

with st.sidebar:
    threshold = st.slider(
        "Próg modelu: odmowa, gdy P(niespłaty) ≥",
        min_value=0.05,
        max_value=0.70,
        value=DEFAULT_THRESHOLD,
        step=0.01,
    )
    cost_fa = st.number_input(
        "Koszt udzielenia kredytu klientowi, który nie spłaci",
        min_value=0.0,
        value=float(COST_FALSE_APPROVE),
        step=0.5,
    )
    cost_fr = st.number_input(
        "Koszt odmowy klientowi, który by spłacił",
        min_value=0.0,
        value=float(COST_FALSE_REJECT),
        step=0.5,
    )
    st.caption("Domyślna proporcja kosztów 5:1 to założenie (ADR-003), nie dane z banku.")
    if cost_fa + cost_fr > 0:
        st.caption(f"Próg optymalny kosztowo dla tych kosztów: {cost_fr / (cost_fa + cost_fr):.2f}")

table, cms, curves = get_results(threshold, cost_fa, cost_fr)

n_test = int(next(iter(cms.values())).to_numpy().sum())
st.markdown(summary(table, threshold))
st.caption(
    f"Zbiór testowy: {n_test:,} wniosków (25% danych). ".replace(",", " ")
    + "Reguły mają stałą decyzję; próg dotyczy tylko modeli. "
    "Precyzja i czułość liczone dla wykrywania niespłat (odmowa)."
)

higher = ["AUC", "Gini", "Precyzja", "Czułość"]
lower = ["Błędne akceptacje", "Błędne odmowy", "Koszt błędów", "Koszt na 1 000 wniosków"]
st.subheader("Metryki (zielone = najlepszy w kolumnie)")
st.dataframe(
    table.style.highlight_max(subset=higher, color="#2e7d3240")
    .highlight_min(subset=lower, color="#2e7d3240")
    .format("{:.3f}", subset=["AUC", "Gini", "Precyzja", "Czułość"])
    .format("{:.1%}", subset=["Odsetek akceptacji"])
    .format("{:,.0f}", subset=lower, thousands=" "),
    width="stretch",
)

left, right = st.columns(2)
with left:
    st.subheader("Krzywa ROC")
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, c in curves.items():
        ax.plot(c["fpr"], c["tpr"], label=f"{name} (AUC {table.loc[name, 'AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="Losowo")
    ax.set_xlabel("Odsetek dobrych klientów odrzuconych (FPR)")
    ax.set_ylabel("Odsetek niespłat wykrytych (TPR)")
    ax.legend(loc="lower right")
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.subheader("Koszt błędów na 1 000 wniosków")
    st.bar_chart(table["Koszt na 1 000 wniosków"], horizontal=True)

st.subheader("Macierze pomyłek (wiersze: rzeczywistość, kolumny: decyzja)")
for col, (name, cm) in zip(st.columns(len(cms)), cms.items(), strict=True):
    with col:
        st.markdown(f"**{name}**")
        st.table(cm)
