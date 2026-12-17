"""Production du jeu nettoyé et contrôle du découpage chronologique."""

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.data.download import DatasetError
from src.data.loader import load_raw
from src.preprocessing.cleaning import clean
from src.preprocessing.split import chronological_split
from src.utils.config import get_path
from src.utils.logging_config import get_logger

logger = get_logger("preprocessing")


def clean_path() -> Path:
    return get_path("processed_data") / "traffic_clean.parquet"


def load_clean(spark: SparkSession) -> DataFrame:
    """Charge le jeu nettoyé produit par `python main.py preprocess`."""
    if not clean_path().is_dir():
        raise DatasetError("Données nettoyées absentes. Lancez : python main.py preprocess")
    return spark.read.parquet(str(clean_path()))


def run_preprocessing(spark: SparkSession) -> DataFrame:
    """Nettoie le dataset, l'enregistre en Parquet et journalise le découpage."""
    raw = load_raw(spark)
    cleaned = clean(raw).orderBy("date_time").coalesce(1)
    cleaned.write.mode("overwrite").parquet(str(clean_path()))

    result = load_clean(spark)
    total = result.count()
    logger.info("%d lignes brutes -> %d heures uniques", raw.count(), total)
    for name, part in chronological_split(result)._asdict().items():
        row = part.agg(
            F.count("*").alias("n"),
            F.date_format(F.min("date_time"), "yyyy-MM-dd").alias("first"),
            F.date_format(F.max("date_time"), "yyyy-MM-dd").alias("last"),
            F.avg("traffic_volume").alias("mean"),
        ).first()
        logger.info(
            "%-10s : %6d heures (%.1f %%), du %s au %s, volume moyen %.0f",
            name, row["n"], 100 * row["n"] / total, row["first"], row["last"], row["mean"],
        )
    return result
