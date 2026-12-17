"""Prédiction du volume et du niveau de congestion d'une situation saisie."""

from datetime import date, datetime, time

import streamlit as st

from ui_common import level_badge, number, resources, table
from src.features.holidays import FIRST_YEAR, LAST_YEAR, holiday_calendar
from src.models.predict import InvalidSituationError, predict_one

WEATHER = {
    "Clear": "Ciel dégagé", "Clouds": "Nuageux", "Mist": "Brume", "Haze": "Brume sèche",
    "Fog": "Brouillard", "Drizzle": "Bruine", "Rain": "Pluie", "Snow": "Neige",
    "Thunderstorm": "Orage", "Smoke": "Fumée", "Squall": "Bourrasques",
}

st.title("Prédiction du trafic")
st.write("Décrivez une situation pour estimer le volume de trafic et le niveau de congestion.")

with st.form("situation"):
    first, second, third = st.columns(3)
    day = first.date_input(
        "Date", value=date(2018, 7, 10), format="DD/MM/YYYY",
        min_value=date(FIRST_YEAR, 1, 1), max_value=date(LAST_YEAR, 12, 31),
    )
    hour = second.slider("Heure", 0, 23, 17, format="%d h")
    weather = third.selectbox("Météo", list(WEATHER), format_func=WEATHER.get)
    temperature = first.number_input("Température (°C)", -40, 45, 20)
    clouds = second.slider("Couverture nuageuse (%)", 0, 100, 20)
    submitted = st.form_submit_button("Prédire", type="primary")

if submitted:
    spark, model, thresholds = resources()
    when = datetime.combine(day, time(hour))
    try:
        volume = predict_one(spark, model, when, temperature, clouds, weather)
    except InvalidSituationError as error:
        st.error(str(error))
        st.stop()

    holiday = holiday_calendar().get(day)
    day_off = int(day.weekday() >= 5 or holiday is not None)
    usual = table("profil_horaire").query("jour_non_ouvre == @day_off and hour == @hour")
    gap = volume / usual["volume"].iloc[0] - 1

    left, right = st.columns(2)
    with left:
        st.metric(
            "Volume prédit", f"{number(volume)} véh./h",
            delta=f"{100 * gap:+.0f} % par rapport à la moyenne de ce créneau", delta_color="off",
        )
        level_badge(thresholds.label_of(volume))
        if holiday:
            st.caption(f"Jour férié : {holiday}. Les prédictions y sont moins précises.")
    with right:
        st.markdown(
            f"""
| Niveau | Véhicules par heure |
|---|---|
| Faible | jusqu'à {number(thresholds.moderate)} |
| Modérée | jusqu'à {number(thresholds.high)} |
| Élevée | au-delà |
"""
        )

st.caption(
    "Le modèle est entraîné sur la période 2012-2016. Pour une autre année, il suppose que les "
    "habitudes de circulation n'ont pas changé."
)
