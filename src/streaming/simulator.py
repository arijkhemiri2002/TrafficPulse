"""Simulation de l'arrivée continue d'observations, par dépôt de fichiers CSV."""

import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.data.loader import load_raw
from src.utils.logging_config import get_logger

logger = get_logger("streaming.simulator")


def load_period(spark: SparkSession, start: str, days: int) -> pd.DataFrame:
    """Extrait les observations brutes d'une période, répétitions et anomalies comprises."""
    first = datetime.fromisoformat(start)
    # Passage par du texte : un datetime Python serait converti selon le fuseau du PC.
    begin, end = (
        F.lit(str(day)).cast("timestamp_ntz") for day in (first, first + timedelta(days=days))
    )
    period = load_raw(spark).filter((F.col("date_time") >= begin) & (F.col("date_time") < end))
    return period.orderBy("date_time").toPandas()


def drop_files(
    observations: pd.DataFrame,
    target: Path,
    hours_per_file: int,
    interval_seconds: float,
    stop: threading.Event | None = None,
) -> int:
    """Dépose les observations dans l'ordre chronologique et retourne le nombre de fichiers.

    Chaque fichier est écrit sous un nom caché, ignoré par Spark, puis renommé :
    le flux ne peut donc pas lire un fichier incomplet.
    """
    target.mkdir(parents=True, exist_ok=True)
    slots = observations["date_time"].dt.floor(f"{hours_per_file}h")
    count = 0
    for slot, rows in observations.groupby(slots):
        if stop is not None and stop.is_set():
            break
        name = f"trafic_{slot:%Y%m%d_%H}h.csv"
        temporary = target / f".{name}.tmp"
        rows.to_csv(temporary, index=False, date_format="%Y-%m-%d %H:%M:%S")
        os.replace(temporary, target / name)
        count += 1
        logger.debug("Fichier déposé : %s (%d lignes)", name, len(rows))
        # Spark lit les fichiers par date de modification : un écart minimal
        # garantit que l'ordre chronologique est respecté.
        time.sleep(max(interval_seconds, 0.05))
    return count
