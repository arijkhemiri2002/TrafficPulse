"""Résultats de la régression et de la catégorisation de la congestion."""

import streamlit as st

from ui_common import decimal, figure, number, table

st.title("Résultats des modèles")
regression, congestion = st.tabs(["Volume de trafic", "Niveau de congestion"])

NUMBER = st.column_config.NumberColumn
PERCENT = NUMBER(format="percent")

with regression:
    reference, selected = (row for _, row in table("modeles_test").iterrows())
    st.subheader(f"Modèle retenu : {selected['modele']}")
    st.write("Scores sur le test (octobre 2017 à septembre 2018), jamais vu à l'entraînement.")
    columns = st.columns(3)
    for column, name, show in zip(columns, ("mae", "rmse", "r2"), (number, number, decimal)):
        column.metric({"mae": "MAE", "rmse": "RMSE", "r2": "R²"}[name], show(selected[name]))
        column.caption(f"Référence naïve : {show(reference[name])}")
    figure("09_comparaison_modeles", "Comparaison sur la validation, qui a servi à choisir le modèle.")
    figure("10_reel_predit", "Le trafic est bien reproduit, sauf autour du 4 juillet, surestimé.")
    left, right = st.columns(2)
    with left:
        figure("11_erreur_par_heure", "L'erreur est maximale aux heures de pointe.")
    with right:
        figure("12_importance", "L'heure explique l'essentiel du volume.")
    with st.expander("Toutes les configurations testées"):
        st.dataframe(
            table("modeles_validation"),
            hide_index=True,
            column_config={
                "modele": "Modèle", "parametres": "Paramètres",
                "mae": NUMBER("MAE", format="%.1f"), "rmse": NUMBER("RMSE", format="%.1f"),
                "r2": NUMBER("R²", format="%.4f"), "duree_s": NUMBER("Durée (s)", format="%.0f"),
            },
        )

with congestion:
    st.write(
        "Le niveau est déduit du volume prédit, comparé à deux seuils : la médiane et le "
        "troisième quartile du train."
    )
    metrics = {
        "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score"
    }
    result = table("congestion_test").iloc[-1]
    for column, (name, label) in zip(st.columns(4), metrics.items()):
        column.metric(label, f"{decimal(100 * result[name], 1)} %")
    figure("14_matrices_confusion", "Faible et Élevée ne sont presque jamais confondues.")
    left, right = st.columns(2)
    config = {name: NUMBER(label, format="%.3f") for name, label in metrics.items()}
    with left:
        st.markdown("**Comparaison des approches (test)**")
        st.dataframe(
            table("congestion_test"), hide_index=True, column_config={"modele": "Approche"} | config
        )
    with right:
        st.markdown("**Détail par niveau (test)**")
        st.dataframe(
            table("congestion_par_niveau"), hide_index=True,
            column_config={"niveau": "Niveau", "heures": "Heures"} | config,
        )
