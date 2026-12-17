"""Chargement du CSV brut avec un schéma explicite et contrôle de conformité."""

from dataclasses import dataclass
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampNTZType,
)

from src.data.download import DatasetError, dataset_path
from src.utils.logging_config import get_logger

logger = get_logger("data.loader")

TIMESTAMP_FORMAT = "yyyy-MM-dd HH:mm:ss"

# Schéma explicite : pas d'inférence, donc des types stables, réutilisables
# par Structured Streaming. Les dates sont en heure locale sans fuseau :
# TIMESTAMP_NTZ garantit qu'aucune conversion ne décale les heures.
RAW_SCHEMA = StructType(
    [
        StructField("holiday", StringType()),
        StructField("temp", DoubleType()),
        StructField("rain_1h", DoubleType()),
        StructField("snow_1h", DoubleType()),
        StructField("clouds_all", IntegerType()),
        StructField("weather_main", StringType()),
        StructField("weather_description", StringType()),
        StructField("date_time", TimestampNTZType()),
        StructField("traffic_volume", IntegerType()),
    ]
)


@dataclass(frozen=True)
class DatasetSummary:
    """Contrôles de base calculés sur les données chargées."""

    rows: int
    distinct_hours: int
    null_cells: int
    first_date: str
    last_date: str
    min_volume: int
    max_volume: int


def load_raw(spark: SparkSession, path: Path | None = None) -> DataFrame:
    """Charge le CSV brut sans aucune modification des valeurs.

    FAILFAST interrompt la lecture si une ligne ne respecte pas le schéma, et
    enforceSchema=false vérifie que l'en-tête correspond aux colonnes attendues.
    """
    source = path or dataset_path()
    if not source.is_file():
        raise DatasetError(
            f"Dataset introuvable : {source}. Lancez d'abord : python main.py download"
        )
    return (
        spark.read.schema(RAW_SCHEMA)
        .option("header", True)
        .option("enforceSchema", False)
        .option("mode", "FAILFAST")
        .option("timestampNTZFormat", TIMESTAMP_FORMAT)
        .csv(str(source))
    )


def summarize(df: DataFrame) -> DatasetSummary:
    """Calcule les contrôles de base en une seule action Spark."""
    null_cells = sum(F.sum(F.col(name).isNull().cast("int")) for name in df.columns)
    row = df.agg(
        F.count("*").alias("rows"),
        F.countDistinct("date_time").alias("distinct_hours"),
        null_cells.alias("null_cells"),
        F.date_format(F.min("date_time"), TIMESTAMP_FORMAT).alias("first_date"),
        F.date_format(F.max("date_time"), TIMESTAMP_FORMAT).alias("last_date"),
        F.min("traffic_volume").alias("min_volume"),
        F.max("traffic_volume").alias("max_volume"),
    ).first()
    return DatasetSummary(**row.asDict())


def validate(df: DataFrame, expected_rows: int) -> DatasetSummary:
    """Vérifie le volume de données et la validité des champs indispensables."""
    summary = summarize(df)
    if summary.rows != expected_rows:
        raise DatasetError(f"{summary.rows} lignes chargées au lieu de {expected_rows}")
    unusable = df.filter(F.col("date_time").isNull() | F.col("traffic_volume").isNull()).count()
    if unusable:
        raise DatasetError(f"{unusable} lignes sans date ou sans volume de trafic")
    logger.info("Dataset conforme : %s", summary)
    return summary
