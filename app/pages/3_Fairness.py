import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score

from creditscoring.data import TARGET, load_data, train_test_split_data
from creditscoring.fairness import (
    DI_THRESHOLD,
    MITIGATION_ATTR,
    fairness_summary,
    group_report,
    load_mitigated,
    mitigated_default_proba,
)
from creditscoring.models import DEFAULT_THRESHOLD, MODEL_NAMES, load_models, predict_default_proba
from creditscoring.rules import apply_rules, rules_score

st.set_page_config(page_title="Fairness", page_icon="⚖️", layout="wide")

APPROACHES = {"rules": "Reguły", **MODEL_NAMES}
ATTRIBUTES = {"sex": "Płeć", "age_group": "Grupa wieku"}
MITIGATED = "mitigated"


@st.cache_data
def test_set() -> pd.DataFrame:
    return train_test_split_data(load_data())[1]


@st.cache_resource
def models() -> dict:
    return load_models() | {MITIGATED: load_mitigated()}


@st.cache_data
def risk(approach: str):
    """Risk score on the test set: P(default) for models, weighted failed rules for rules."""
    df = test_set()
    if approach == "rules":
        return rules_score(df).to_numpy()
    if approach == MITIGATED:
        return mitigated_default_proba(models()[MITIGATED], df)
    return predict_default_proba(models()[approach], df)


@st.cache_data
def approvals(approach: str, threshold: float):
    if approach == "rules":
        return apply_rules(test_set())["approve"].to_numpy()
    return risk(approach) < threshold


@st.cache_data
def auc(approach: str) -> float:
    return roc_auc_score(test_set()[TARGET], risk(approach))


def approval_chart(report: pd.DataFrame):
    rates = report["approval_rate"]
    line = DI_THRESHOLD * rates.max()
    fig, ax = plt.subplots(figsize=(5, 3))
    colors = ["#d62728" if r < line else "#1f77b4" for r in rates]
    ax.bar(rates.index.astype(str), rates, color=colors)
    ax.axhline(line, color="black", linestyle="--", label=f"80% najwyższego odsetka ({line:.0%})")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Odsetek akceptacji")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def di_text(m: pd.Series) -> str:
    # NaN when no group gets any approval (very low threshold).
    return "–" if pd.isna(m.disparate_impact) else f"{m.disparate_impact:.2f}"


def show(title: str, approve, attribute: str) -> pd.Series:
    st.subheader(title)
    m = fairness_summary(test_set(), approve).loc[attribute]
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Disparate impact",
        di_text(m),
        help="Najniższy / najwyższy odsetek akceptacji między grupami. "
        "Reguła 80%: wynik ≥ 0.8 oznacza brak istotnej dysproporcji.",
    )
    c2.metric(
        "Różnica parytetu demograficznego",
        f"{m.dp_difference:.1%}",
        help="Różnica między najwyższym a najniższym odsetkiem akceptacji w grupach.",
    )
    c3.metric(
        "Różnica równych szans",
        f"{m.eo_difference:.1%}",
        help="Różnica odsetka akceptacji wśród klientów, którzy faktycznie spłacili.",
    )
    if pd.isna(m.disparate_impact):
        st.markdown("⚠️ Przy tym progu nikt nie dostaje kredytu")
    elif m.passes_80_rule:
        st.markdown("✅ Reguła 80% spełniona")
    else:
        st.markdown("⚠️ Reguła 80% niespełniona: dysproporcja między grupami")
    report = group_report(test_set(), approve, attribute)
    fig = approval_chart(report)
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(
        report.rename_axis(ATTRIBUTES[attribute]).rename(
            columns={
                "count": "Liczba klientów",
                "approval_rate": "Odsetek akceptacji",
                "equal_opportunity": "Akceptacja wśród spłacających",
                "default_rate": "Odsetek niespłaconych",
            }
        ),
        column_config={
            c: st.column_config.NumberColumn(format="percent")
            for c in (
                "Odsetek akceptacji",
                "Akceptacja wśród spłacających",
                "Odsetek niespłaconych",
            )
        },
    )
    return m


st.title("Fairness: czy decyzje nie dyskryminują żadnej grupy?")
st.caption(
    "Zbiór testowy (7 500 klientów). Korzystna decyzja = przyznanie kredytu. "
    "Płeć i wiek **nie są wejściem** reguł ani modeli (ADR-003), więc różnice biorą się "
    "z cech pośrednich (proxy), np. limitu kredytowego czy historii spłat. "
    "Nie stosujemy osobnych progów dla grup – to byłoby jawne nierówne traktowanie."
)

c1, c2 = st.columns(2)
# The toggle is drawn later, but its session state already holds the clicked value.
mitigate_on = st.session_state.get("mitigate", False)
approach = c1.radio(
    "Podejście",
    list(APPROACHES),
    format_func=APPROACHES.get,
    horizontal=True,
    key="approach",
    disabled=mitigate_on,
)
attribute = c2.radio(
    "Grupa", list(ATTRIBUTES), format_func=ATTRIBUTES.get, horizontal=True, key="attribute"
)
threshold = c1.slider(
    "Próg odmowy: P(niespłaty) ≥",
    0.02,
    0.6,
    float(DEFAULT_THRESHOLD),
    0.01,
    key="threshold",
    disabled=approach == "rules" and not mitigate_on,
    help="Domyślnie próg kosztowo optymalny 1/6 (błędna akceptacja kosztuje 5, błędna odmowa 1).",
)
mitigate = c2.toggle("Model z korektą Fairlearn", key="mitigate")
if not mitigate:
    if approach == "rules":
        c1.caption("Reguły dają decyzję tak/nie, próg ich nie dotyczy.")
    show(APPROACHES[approach], approvals(approach, threshold), attribute)
    st.stop()

# Compare the mitigated model with its own base, so the AUC change is the cost of fairness
# alone and not of switching models.
BASE = "logreg"
st.caption(
    "Korekta: Fairlearn ExponentiatedGradient (ograniczenie TruePositiveRateParity) na bazie "
    "regresji logistycznej. Wyrównuje między grupami wieku (tam dysproporcja jest największa) "
    "odsetek odmów wśród klientów, którzy nie spłacili. Wiek jest użyty tylko przy trenowaniu, "
    "nigdy przy decyzji (ADR-005). Porównujemy z tym samym modelem bez korekty; "
    "wybór podejścia wraca po wyłączeniu przełącznika."
)
before = approvals(BASE, threshold)
after = approvals(MITIGATED, threshold)
left, right = st.columns(2)
with left:
    m_before = show(APPROACHES[BASE], before, attribute)
with right:
    m_after = show(f"{APPROACHES[BASE]} + Fairlearn", after, attribute)

st.subheader("Porównanie: sprawiedliwość vs trafność")
st.dataframe(
    pd.DataFrame(
        {
            "Przed": [
                m_before.disparate_impact,
                m_before.dp_difference,
                m_before.eo_difference,
                before.mean(),
                auc(BASE),
            ],
            "Po korekcie": [
                m_after.disparate_impact,
                m_after.dp_difference,
                m_after.eo_difference,
                after.mean(),
                auc(MITIGATED),
            ],
        },
        index=[
            f"Disparate impact ({ATTRIBUTES[attribute].lower()})",
            "Różnica parytetu demograficznego",
            "Różnica równych szans",
            "Odsetek akceptacji (ogółem)",
            "AUC (trafność)",
        ],
    ).style.format("{:.3f}")
)
auc_before, auc_after = auc(BASE), auc(MITIGATED)
auc_change = f"AUC {auc_before:.3f} → {auc_after:.3f} ({auc_after - auc_before:+.3f})"
if attribute != MITIGATION_ATTR:
    st.info("Korekta była trenowana dla grupy wieku; dla płci pokazujemy jej efekt uboczny.")
if m_after.passes_80_rule:
    st.success(
        f"Po korekcie disparate impact = {di_text(m_after)} ≥ 0.8 (reguła 80% "
        f"spełniona). Trafność: {auc_change}."
    )
else:
    st.warning(
        f"Disparate impact po korekcie = {di_text(m_after)} < 0.8 przy tym progu. "
        f"Kompromis sprawiedliwość–trafność: {auc_change}. Spróbuj progu bliżej domyślnego."
    )
