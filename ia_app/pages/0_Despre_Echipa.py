"""Page 0 — Despre Echipă (About the Team).

Displays team name, members with photos, year, and discipline.
Replace assets/member_X.png with actual photos.
Edit TEAM_INFO below with real names.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from PIL import Image

st.set_page_config(page_title="Despre Echipă", page_icon="👥", layout="wide")

# ── EDIT THIS SECTION WITH REAL DATA ─────────────────────────────────────────
TEAM_INFO = {
    "team_name": "Echipa Echipa",
    "discipline": "Inteligență Artificială",
    "year": "Anul III, 2025-2026",
    "university": "Universitatea Ștefan cel Mare, Suceava",
    "members": [
        {
            "name": "Rotariu David",
            "role": "Algoritmi TSP",
            "photo": "assets/img.png",
        },
        {
            "name": "Onofrei Vlad",
            "role": "NLP & Clasificare",
            "photo": "assets/img_1.png",
        },
        {
            "name": "Baroiu Vladut",
            "role": "Vizualizări & GUI",
            "photo": "assets/img_2.png",
        },
    ],
}
# ─────────────────────────────────────────────────────────────────────────────

# Header
st.markdown(
    f"""
    <div style='text-align:center; padding: 2rem 0 1rem 0;'>
        <h1 style='font-size:2.8rem; margin-bottom:0.2rem;'>👥 {TEAM_INFO["team_name"]}</h1>
        <p style='font-size:1.2rem; color:#666; margin:0;'>{TEAM_INFO["discipline"]}</p>
        <p style='font-size:1rem; color:#888; margin:0;'>{TEAM_INFO["year"]} &nbsp;·&nbsp; {TEAM_INFO["university"]}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# Team members
st.subheader("Membrii echipei")
members = TEAM_INFO["members"]
cols = st.columns(len(members))

for col, member in zip(cols, members):
    with col:
        # Photo
        photo_path = os.path.join(
            os.path.dirname(__file__), "..", member["photo"]
        )
        try:
            img = Image.open(photo_path)
            st.image(img, use_container_width=True)
        except Exception:
            st.image(
                os.path.join(os.path.dirname(__file__), "..", "assets/member_1.png"),
                use_container_width=True,
            )

        st.markdown(
            f"""
            <div style='text-align:center; margin-top:0.5rem;'>
                <p style='font-size:1.1rem; font-weight:700; margin:0;'>{member["name"]}</p>
                <p style='font-size:0.9rem; color:#666; margin:0;'>{member["role"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# Project description
st.subheader("Despre proiect")
st.markdown(
    f"""
    Această aplicație a fost dezvoltată în cadrul disciplinei **{TEAM_INFO["discipline"]}**
    și implementează o suită completă de algoritmi de inteligență artificială aplicați pe
    două probleme clasice:

    **Problema Comis-Voiajorului (TSP)** — implementare și comparare a cinci algoritmi:
    - **BKT** — Backtracking cu branch-and-bound, solver exact
    - **NN** — Nearest Neighbour, euristică greedy constructivă
    - **HC** — Hill Climbing cu restarturi aleatoare, căutare locală
    - **SA** — Recoacere Simulată, căutare locală probabilistică
    - **GA** — Algoritm Genetic, optimizare bazată pe populație

    **Clasificare de text (NLP)** — clasificare supervizată pe trei seturi de date în
    limba engleză, folosind TF-IDF și dicționare specializate, cu modele Naive Bayes,
    Regresie Logistică și SVM liniar.
    """
)

st.divider()

# Tech stack
st.subheader("Tehnologii folosite")
tc1, tc2, tc3 = st.columns(3)
with tc1:
    st.info("**Limbaj**\n\nPython 3.10+")
with tc2:
    st.info("**GUI**\n\nStreamlit 1.41")
with tc3:
    st.info("**Biblioteci**\n\nNumPy · Pandas · Matplotlib · scikit-learn")
