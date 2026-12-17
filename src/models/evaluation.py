"""Métriques de régression, référence naïve et analyse des erreurs."""

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.features.temporal import temporal_transformer
from src.preprocessing.pipeline import TARGET

PREDICTION = "prediction"
METRICS = ("mae", "rmse", "r2")


def clip_prediction(df: DataFrame) -> DataFrame:
    """Un volume ne peut pas être négatif : les prédictions sont bornées à 0."""
    return df.withColumn(PREDICTION, F.greatest(F.col(PREDICTION), F.lit(0.0)))


def evaluate(predictions: DataFrame) -> dict[str, float]:
    """Calcule MAE, RMSE et R²."""
    evaluator = RegressionEvaluator(labelCol=TARGET, predictionCol=PREDICTION)
    return {name: evaluator.evaluate(predictions, {evaluator.metricName: name}) for name in METRICS}


def baseline_predictions(train: DataFrame, target: DataFrame) -> DataFrame:
    """Référence naïve : volume moyen du train pour la même heure et le même type de jour."""
    temporal = temporal_transformer()
    means = temporal.transform(train).groupBy("hour_profile").agg(F.avg(TARGET).alias(PREDICTION))
    return temporal.transform(target).join(F.broadcast(means), "hour_profile")


def errors_by(predictions: DataFrame, column: str) -> DataFrame:
    """Erreur absolue moyenne et biais (prédit moins réel) pour chaque modalité."""
    error = F.col(PREDICTION) - F.col(TARGET)
    return (
        predictions.groupBy(column)
        .agg(
            F.count("*").alias("heures"),
            F.avg(TARGET).alias("volume_moyen"),
            F.avg(F.abs(error)).alias("mae"),
            F.avg(error).alias("biais"),
        )
        .orderBy(column)
    )
