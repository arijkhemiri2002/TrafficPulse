"""Vue d'ensemble : chiffres clés du trafic."""

import streamlit as st

from ui_common import figure, number, table

st.title("Trafic de l'autoroute I-94")
st.write(
    "Volume horaire mesuré entre Minneapolis et Saint Paul, en direction de l'ouest, d'octobre 2012 à septembre 2018. "
    "L'application prédit ce volume et en déduit un niveau de congestion."
)

summary, quality = table("resume_volume").iloc[0], table("qualite").iloc[0]
profile = table("profil_horaire").query("jour_non_ouvre == 0")
peak = profile.loc[profile["volume"].idxmax()]

columns = st.columns(4)
columns[0].metric("Heures analysées", number(quality["heures_uniques"]))
columns[1].metric("Volume moyen", f"{number(summary['moyenne'])} véh./h")
columns[2].metric("Volume maximal", f"{number(summary['maximum'])} véh./h")
columns[3].metric("Heure la plus chargée", f"{int(peak['hour'])} h", help="Jours ouvrés")

left, right = st.columns(2)
with left:
    figure("02_profil_horaire", "Deux pics les jours ouvrés, un plateau les autres jours.")
with right:
    figure("13_niveaux_par_heure", "La congestion élevée se concentre de 6 h à 9 h et de 14 h à 17 h.")
