import streamlit as st

st.set_page_config(page_title="Scoring kredytowy", page_icon="💳", layout="wide")

st.title("Scoring kredytowy: reguły vs model")
st.markdown(
    """
Narzędzie dla analityka kredytowego. Rekomenduje decyzję (udzielić / odmówić),
podaje jej powody prostym językiem i sprawdza, czy decyzje nie dyskryminują
żadnej grupy (płeć, wiek).

**Zakładki (menu po lewej):**
- **Wniosek** – formularz wnioskodawcy, decyzja reguł i modelu obok siebie, 3 główne powody.
- **Porównanie** – reguły vs regresja logistyczna vs LightGBM: AUC, macierz pomyłek, koszt błędów.
- **Fairness** – metryki per płeć i grupa wieku, suwak progu, model z korektą Fairlearn.
- **Wsad** – wgranie CSV z wnioskami, decyzje i wyjaśnienia do pobrania.

Dane: *Default of Credit Card Clients* (Tajwan, 2005, 30 000 klientów, UCI, CC BY 4.0).
Płeć, wiek, wykształcenie i stan cywilny **nie są wejściem modelu** – służą tylko do audytu.
"""
)
