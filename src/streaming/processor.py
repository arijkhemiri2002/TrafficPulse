"""Traitement continu des observations avec Spark Structured Streaming.

Aucun apprentissage n'a lieu ici : le modèle et les seuils, préparés en batch,
sont seulement rechargés et appliqués.
"""

from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.streaming import StreamingQuery

from src.congestion.levels import CongestionThresholds, level_name
from src.data.loader import RAW_SCHEMA, TIMESTAMP_FORMAT
from src.models.evaluation import PREDICTION
from src.models.predict import predict_volume
from src.preprocessing.cleaning import clean
from src.preprocessing.pipeline import TARGET


def read_observations(spark: SparkSession, source: Path) -> DataFrame:
    """Lit les nouveaux fichiers au fur et à mesure, un par micro-lot.

    Contrairement au chargement historique, une ligne illisible est écartée au
    lieu d'interrompre le flux.
    """
    return (
        spark.readStream.schema(RAW_SCHEMA)
        .option("header", True)
        .option("mode", "PERMISSIVE")
        .option("timestampNTZFormat", TIMESTAMP_FORMAT)
        .option("maxFilesPerTrigger", 1)
        .csv(str(source))
        .filter(F.col("date_time").isNotNull() & (F.col(TARGET) >= 0))
    )


def hourly_observations(raw: DataFrame, watermark: str) -> DataFrame:
    """Nettoie le flux et ne garde qu'une observation par heure.

    Le watermark exige le type TIMESTAMP. La session étant en UTC, la conversion
    ne modifie pas l'heure locale.
    """
    events = raw.withColumn("date_time", F.col("date_time").cast("timestamp"))
    return clean(events.withWatermark("date_time", watermark))


def with_predictions(
    hourly: DataFrame, model: PipelineModel, thresholds: CongestionThresholds
) -> DataFrame:
    """Ajoute le volume attendu par le modèle et les niveaux observé et prévu."""
    inputs = hourly.withColumn("date_time", F.col("date_time").cast("timestamp_ntz"))
    return predict_volume(model, inputs).select(
        "date_time",
        "weather_main",
        F.col(TARGET).alias("volume_observe"),
        F.round(PREDICTION).cast("int").alias("volume_prevu"),
        (F.col(TARGET) - F.round(PREDICTION)).cast("int").alias("ecart"),
        level_name(thresholds.index(TARGET)).alias("niveau_observe"),
        level_name(thresholds.index(PREDICTION)).alias("niveau_prevu"),
    )


def window_statistics(
    hourly: DataFrame, thresholds: CongestionThresholds, duration: str
) -> DataFrame:
    """Statistiques du trafic observé par fenêtre de temps."""
    return (
        hourly.groupBy(F.window("date_time", duration))
        .agg(
            F.count("*").alias("heures"),
            F.round(F.avg(TARGET)).cast("int").alias("volume_moyen"),
            F.max(TARGET).alias("volume_max"),
            F.count_if(thresholds.index(TARGET) == 2).alias("heures_congestion_elevee"),
        )
        .select(
            F.col("window.start").cast("timestamp_ntz").alias("debut"),
            F.col("window.end").cast("timestamp_ntz").alias("fin"),
            "heures", "volume_moyen", "volume_max", "heures_congestion_elevee",
        )
    )


def start_sink(df: DataFrame, name: str, root: Path) -> StreamingQuery:
    """Écrit un flux en Parquet. Le checkpoint permet de reprendre sans perte ni doublon."""
    return (
        df.writeStream.queryName(name)
        .format("parquet")
        .outputMode("append")
        .option("path", str(root / name))
        .option("checkpointLocation", str(root / "checkpoints" / name))
        .start()
    )
