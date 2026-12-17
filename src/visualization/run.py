"""Production des tableaux CSV et des figures PNG de reports/."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from pyspark.sql import DataFrame, SparkSession

from src.data.loader import load_raw
from src.features.temporal import temporal_transformer
from src.preprocessing.run import load_clean
from src.utils.config import get_path
from src.utils.logging_config import get_logger
from src.visualization import eda_plots as plots
from src.visualization import eda_stats as stats
from src.visualization import model_plots

logger = get_logger("eda")


def compute_tables(spark: SparkSession, raw: DataFrame, cleaned: DataFrame) -> dict[str, pd.DataFrame]:
    """Calcule avec Spark tous les tableaux agrégés de l'analyse."""
    df = temporal_transformer().transform(cleaned).cache()
    try:
        tables = {
            "qualite": stats.data_quality(raw),
            "resume_volume": stats.volume_summary(df),
            "distribution": stats.volume_distribution(df),
            "profil_horaire": stats.hourly_profile(df),
            "heures_de_pointe": stats.peak_hours(df),
            "jour_heure": stats.hour_by_weekday(df),
            "serie_mensuelle": stats.monthly_series(df),
            "par_jour_semaine": stats.daily_average_by(df, "day_of_week"),
            "par_mois": stats.daily_average_by(df, "month"),
            "par_saison": stats.daily_average_by(df, "season"),
            "par_annee": stats.daily_average_by(df, "year"),
            "effet_meteo": stats.deviation_by(df, "weather_main"),
            "effet_temperature": stats.temperature_effect(df),
            "effet_feries": stats.holiday_effect(spark, df, raw),
            "fiabilite_capteurs": stats.sensor_reliability(df),
            "correlations": stats.correlations(df),
            "jours_atypiques": stats.lowest_days(df),
        }
        return {name: table.toPandas() for name, table in tables.items()}
    finally:
        df.unpersist()


def build_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    return {
        "01_distribution": plots.plot_distribution(tables["distribution"], tables["resume_volume"]),
        "02_profil_horaire": plots.plot_hourly_profile(tables["profil_horaire"]),
        "03_jour_heure": plots.plot_heatmap(tables["jour_heure"]),
        "04_serie_mensuelle": plots.plot_monthly_series(tables["serie_mensuelle"]),
        "05_jour_et_mois": plots.plot_calendar_averages(
            tables["par_jour_semaine"], tables["par_mois"]
        ),
        "06_effet_meteo": plots.plot_weather_effect(tables["effet_meteo"]),
        "07_effet_temperature": plots.plot_temperature_effect(tables["effet_temperature"]),
        "08_effet_feries": plots.plot_holiday_effect(tables["effet_feries"]),
    }


def save_figures(figures: dict[str, Figure]) -> None:
    folder = get_path("figures")
    folder.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(folder / f"{name}.png")
        plt.close(figure)


def load_table(name: str) -> pd.DataFrame:
    """Relit un tableau déjà calculé dans reports/tables."""
    return pd.read_csv(get_path("tables") / f"{name}.csv")


def build_model_figures() -> dict[str, Figure]:
    """Figures des modèles, à partir des tableaux produits par l'entraînement."""
    figures = {
        "09_comparaison_modeles": model_plots.plot_model_comparison(load_table("modeles_validation")),
        # Deux semaines incluant le 4 juillet, pour montrer aussi un jour férié.
        "10_reel_predit": model_plots.plot_test_period(load_table("predictions_test"), "2018-06-25"),
        "11_erreur_par_heure": model_plots.plot_error_by_hour(load_table("erreurs_hour")),
    }
    # Absent si le modèle retenu n'est pas un modèle à arbres.
    if (get_path("tables") / "importance_variables.csv").is_file():
        figures["12_importance"] = model_plots.plot_importance(load_table("importance_variables"))
    return figures


def run_model_figures() -> None:
    plt.switch_backend("Agg")
    save_figures(build_model_figures())
    logger.info("Figures des modèles enregistrées dans %s", get_path("figures"))


def run_congestion_figures() -> None:
    plt.switch_backend("Agg")
    matrices = {
        "Volume prédit + seuils (retenu)": load_table("confusion_volume_seuils"),
        "Classifieur dédié": load_table("confusion_classifieur"),
    }
    save_figures(
        {
            "13_niveaux_par_heure": model_plots.plot_levels_by_hour(load_table("niveaux_par_heure")),
            "14_matrices_confusion": model_plots.plot_confusion_matrices(matrices),
        }
    )
    logger.info("Figures de congestion enregistrées dans %s", get_path("figures"))


def run_eda(spark: SparkSession) -> None:
    """Enregistre les tableaux et les figures dans reports/."""
    plt.switch_backend("Agg")
    tables = compute_tables(spark, load_raw(spark), load_clean(spark))
    get_path("tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(get_path("tables") / f"{name}.csv", index=False, float_format="%.4f")
    save_figures(build_figures(tables))
    logger.info("%d tableaux et figures enregistrés dans %s", len(tables), get_path("reports"))
