"""Nettoyage des données brutes : valeurs impossibles et lignes multiples par heure."""

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from src.utils.config import load_config

# Du moins au plus perturbant pour la circulation. Quand une heure possède
# plusieurs libellés météo, le plus perturbant est conservé.
WEATHER_SEVERITY = (
    "Clear",
    "Clouds",
    "Smoke",
    "Haze",
    "Mist",
    "Fog",
    "Drizzle",
    "Rain",
    "Snow",
    "Thunderstorm",
    "Squall",
)


def weather_rank(column: str = "weather_main") -> Column:
    """Rang de sévérité (1 = temps clair, 0 = libellé inconnu)."""
    return F.array_position(F.array(*map(F.lit, WEATHER_SEVERITY)), F.col(column))


def sanitize(df: DataFrame) -> DataFrame:
    """Remplace par null les mesures physiquement impossibles.

    Opération ligne par ligne, donc utilisable en batch comme en streaming.
    L'imputation est faite plus tard, dans le pipeline ajusté sur le train.
    """
    limits = load_config()["cleaning"]
    bounds = {
        "temp": (limits["min_temp_k"], limits["max_temp_k"]),
        "rain_1h": (0, limits["max_rain_mm"]),
    }
    return df.withColumns(
        {
            name: F.when(F.col(name).between(low, high), F.col(name))
            for name, (low, high) in bounds.items()
            if name in df.columns
        }
    )


def one_row_per_hour(df: DataFrame) -> DataFrame:
    """Agrège les lignes d'une même heure en une seule observation.

    Le volume est identique pour toutes les lignes d'une même heure ; seules
    les descriptions météo diffèrent. La colonne `holiday` est abandonnée : elle
    n'est renseignée qu'à minuit et remplacée par un calendrier (src.features.holidays).
    """
    order = F.struct(weather_rank(), F.col("weather_description"))
    return df.groupBy("date_time").agg(
        F.avg("temp").alias("temp"),
        F.max("rain_1h").alias("rain_1h"),
        F.max("snow_1h").alias("snow_1h"),
        F.max("clouds_all").cast("double").alias("clouds_all"),
        F.max_by("weather_main", order).alias("weather_main"),
        F.max_by("weather_description", order).alias("weather_description"),
        F.max("traffic_volume").alias("traffic_volume"),
    )


def clean(df: DataFrame) -> DataFrame:
    """Nettoyage complet du jeu historique."""
    return one_row_per_hour(sanitize(df))
