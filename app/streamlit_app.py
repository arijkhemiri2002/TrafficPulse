"""Interface TrafficPulse. Lancement : streamlit run app/streamlit_app.py"""

import streamlit as st

st.set_page_config(page_title="TrafficPulse", page_icon=":material/traffic:", layout="wide")

st.navigation(
    [
        st.Page("views/overview.py", title="Vue d'ensemble", icon=":material/dashboard:", default=True),
        st.Page("views/eda.py", title="Analyse des données", icon=":material/bar_chart:"),
        st.Page("views/prediction.py", title="Prédiction", icon=":material/online_prediction:"),
        st.Page("views/models.py", title="Résultats des modèles", icon=":material/model_training:"),
        st.Page("views/streaming.py", title="Temps réel", icon=":material/stream:"),
    ]
).run()
