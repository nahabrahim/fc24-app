import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FC 24 : note et valeur", page_icon="⚽")
st.title("⚽ EA Sports FC 24")
st.caption("Estimer la note et la valeur d'un joueur de champ (projet MLF110)")


@st.cache_resource
def charger():
    return joblib.load("modele_note.joblib"), joblib.load("modele_valeur.joblib")


m_note, m_valeur = charger()

tab1, tab2 = st.tabs(["Estimer la note", "Estimer la valeur"])

with tab1:
    st.subheader("Note à partir des statistiques")
    age = st.slider("Âge", 16, 43, 25, key="age_note")
    cols = st.columns(2)
    stats = {}
    for i, nom in enumerate(["pace", "shooting", "passing", "dribbling", "defending", "physic"]):
        stats[nom] = cols[i % 2].slider(nom.capitalize(), 20, 95, 65, key=nom)
    X = pd.DataFrame([{"age": age, **stats}])
    note = float(m_note.predict(X)[0])
    st.metric("Note estimée (overall)", f"{note:.0f}")

with tab2:
    st.subheader("Valeur à partir de la note, du potentiel et de l'âge")
    overall = st.slider("Note (overall)", 45, 95, 70, key="ov")
    potential = st.slider("Potentiel", 45, 95, max(overall, 72), key="pot")
    age_v = st.slider("Âge", 16, 43, 24, key="age_val")
    X = pd.DataFrame([{"overall": overall, "potential": potential, "age": age_v}])
    valeur = float(np.exp(m_valeur.predict(X)[0]))
    st.metric("Valeur estimée", f"{valeur / 1e6:.1f} M€")
    st.caption("Estimation indicative : le modèle ne connaît ni le club, ni le contrat, ni la popularité.")
