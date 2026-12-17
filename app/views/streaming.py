"""Démonstration du traitement Structured Streaming."""

import altair as alt
import pandas as pd
import streamlit as st

from ui_common import number, resources, stream_job
from src.streaming.run import PREDICTIONS, STATISTICS, read_output
from src.visualization.style import BLUE, MUTED, ORANGE

st.title("Traitement en temps réel")
st.write(
    "Un simulateur dépose régulièrement des fichiers de 6 heures d'observations. Spark Structured "
    "Streaming les nettoie, applique le modèle déjà entraîné et détecte la congestion."
)

spark, _, thresholds = resources()
job = stream_job()

controls = st.columns([2, 1, 3], vertical_alignment="bottom")
days = controls[0].slider("Jours simulés", 2, 7, 7, disabled=job.running)
if controls[1].button("Démarrer", type="primary", disabled=job.running):
    job.start(spark, days)
    st.rerun()


def volume_chart(data: pd.DataFrame) -> alt.LayerChart:
    """Volumes observés et prévus, avec le seuil de congestion élevée."""
    names = {"volume_observe": "Observé", "volume_prevu": "Prévu"}
    long = data.rename(columns=names).melt(
        ["date_time", "niveau_observe", "niveau_prevu"], list(names.values()), "Série", "Volume"
    )
    lines = (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("date_time:T", title=None, axis=alt.Axis(format="%d/%m %Hh", labelOverlap=True)),
            y=alt.Y("Volume:Q", title="Véhicules par heure", scale=alt.Scale(domain=[0, 7500])),
            color=alt.Color(
                "Série:N", title=None, legend=alt.Legend(orient="top"),
                scale=alt.Scale(domain=list(names.values()), range=[BLUE, ORANGE]),
            ),
            tooltip=[
                alt.Tooltip("date_time:T", title="Heure", format="%d/%m/%Y %H:%M"),
                alt.Tooltip("Série:N"),
                alt.Tooltip("Volume:Q", format=".0f"),
                alt.Tooltip("niveau_observe:N", title="Niveau observé"),
                alt.Tooltip("niveau_prevu:N", title="Niveau prévu"),
            ],
        )
    )
    limit = pd.DataFrame({"y": [thresholds.high], "texte": ["Seuil de congestion élevée"]})
    rule = alt.Chart(limit).mark_rule(color=MUTED, strokeDash=[5, 4]).encode(y="y:Q")
    label = (
        alt.Chart(limit)
        .mark_text(align="left", dx=4, dy=-7, color=MUTED)
        .encode(x=alt.value(0), y="y:Q", text="texte:N")
    )
    return (lines + rule + label).properties(height=340)


@st.fragment(run_every=2 if job.running else None)
def live_results() -> None:
    if job.error:
        st.error(f"Le flux s'est arrêté : {job.error}")
    results = read_output(spark, PREDICTIONS)
    if results is None:
        message = "Flux démarré, en attente des premières heures…" if job.running else (
            "Aucun résultat. Cliquez sur Démarrer pour lancer la démonstration."
        )
        st.info(message)
        return

    data = results.orderBy("date_time").toPandas()
    if job.running:
        st.info(f"Flux en cours : {len(data)} heures publiées.", icon=":material/autorenew:")
    else:
        st.success(f"Flux terminé : {len(data)} heures publiées.", icon=":material/check:")
    if data.empty:
        return

    agreement = (data["niveau_observe"] == data["niveau_prevu"]).mean()
    columns = st.columns(4)
    columns[0].metric("Dernière heure publiée", f"{data['date_time'].iloc[-1]:%d/%m à %H h}")
    columns[1].metric("Heures en congestion élevée", int((data["niveau_observe"] == "Élevée").sum()))
    columns[2].metric("Écart absolu moyen", f"{number(data['ecart'].abs().mean())} véh./h")
    columns[3].metric("Niveau prévu correct", f"{100 * agreement:.0f} %")
    st.altair_chart(volume_chart(data), width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("**Dernières heures publiées**")
        st.dataframe(
            data.tail(8).iloc[::-1],
            hide_index=True,
            column_order=["date_time", "volume_observe", "volume_prevu", "niveau_observe", "niveau_prevu"],
            column_config={
                "date_time": st.column_config.DatetimeColumn("Heure", format="DD/MM HH:mm"),
                "volume_observe": "Observé", "volume_prevu": "Prévu",
                "niveau_observe": "Niveau observé", "niveau_prevu": "Niveau prévu",
            },
        )
    with right:
        st.markdown("**Statistiques par fenêtre de 6 heures**")
        statistics = read_output(spark, STATISTICS)
        if statistics is not None:
            st.dataframe(
                statistics.orderBy("debut", ascending=False).limit(8).toPandas(),
                hide_index=True,
                column_order=["debut", "volume_moyen", "volume_max", "heures_congestion_elevee"],
                column_config={
                    "debut": st.column_config.DatetimeColumn("Début", format="DD/MM HH:mm"),
                    "volume_moyen": "Moyenne", "volume_max": "Maximum",
                    "heures_congestion_elevee": "Heures de congestion élevée",
                },
            )
    # Le flux vient de se terminer : on réactive les commandes de la page.
    if was_running and not job.running:
        st.rerun()


was_running = job.running
live_results()
