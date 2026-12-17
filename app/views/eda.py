"""Visualisations de l'analyse exploratoire."""

import streamlit as st

from ui_common import figure, table

st.title("Analyse des données")

rhythm, calendar, weather, quality = st.tabs(
    ["Rythme horaire", "Calendrier", "Météo", "Qualité des données"]
)
with rhythm:
    figure("03_jour_heure", "Les heures de pointe se répètent du lundi au vendredi, à 7 h et 16 h.")
    figure("01_distribution", "Nuits très calmes, régime intermédiaire et journées chargées.")
with calendar:
    figure("05_jour_et_mois", "Le trafic baisse le week-end et légèrement en hiver.")
    figure("08_effet_feries", "L'effet d'un jour férié va de -50 % à Noël à -1 % pour Columbus Day.")
with weather:
    figure(
        "06_effet_meteo",
        "À gauche, la comparaison brute mélange météo et heure de la journée. "
        "À droite, l'heure est neutralisée : seule la neige garde un effet net.",
    )
    figure("07_effet_temperature", "Le trafic diminue par grand froid.")
with quality:
    figure("04_serie_mensuelle", "Aucune donnée n'est disponible d'août 2014 à juin 2015.")
    labels = {
        "lignes": "Lignes brutes",
        "heures_uniques": "Heures uniques",
        "doublons_stricts": "Doublons stricts",
        "heures_absentes": "Heures absentes",
        "temperatures_0K": "Températures à 0 K",
        "pluies_aberrantes": "Pluies aberrantes",
        "volumes_nuls": "Volumes nuls",
    }
    counts = table("qualite").rename(columns=labels).T.reset_index()
    counts.columns = ["Contrôle", "Nombre"]
    st.dataframe(counts, hide_index=True, width="content")
