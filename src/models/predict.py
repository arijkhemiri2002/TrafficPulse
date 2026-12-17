"""Prédiction du volume de trafic avec le modèle sauvegardé."""

from datetime import datetime

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import DoubleType, StringType, StructType, TimestampNTZType

from src.models.evaluation import PREDICTION, clip_prediction
from src.preprocessing.cleaning import WEATHER_SEVERITY, sanitize
from src.utils.spark_session import local_dataframe

INPUT_SCHEMA = (
    StructType()
    .add("date_time", TimestampNTZType())
    .add("temp", DoubleType())
    .add("clouds_all", DoubleType())
    .add("weather_main", StringType())
)


class InvalidSituationError(ValueError):
    """Les caractéristiques saisies ne sont pas valides."""


def predict_volume(model: PipelineModel, df: DataFrame) -> DataFrame:
    """Ajoute la colonne `prediction` (batch ou streaming)."""
    return clip_prediction(model.transform(sanitize(df)))


def predict_one(
    spark: SparkSession,
    model: PipelineModel,
    when: datetime,
    temp_celsius: float,
    clouds: float,
    weather: str,
) -> float:
    """Prédit le volume d'une situation unique saisie par l'utilisateur."""
    if weather not in WEATHER_SEVERITY:
        raise InvalidSituationError(f"Météo inconnue : {weather}. Valeurs : {', '.join(WEATHER_SEVERITY)}")
    if not 0 <= clouds <= 100:
        raise InvalidSituationError("La couverture nuageuse doit être comprise entre 0 et 100 %")
    if not -60 <= temp_celsius <= 55:
        raise InvalidSituationError("La température doit être comprise entre -60 et 55 °C")
    row = (when, temp_celsius + 273.15, float(clouds), weather)
    df = local_dataframe(spark, [row], INPUT_SCHEMA)
    return float(predict_volume(model, df).first()[PREDICTION])
