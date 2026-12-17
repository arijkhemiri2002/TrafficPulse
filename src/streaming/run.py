"""Démonstration complète : simulateur et traitements continus en parallèle."""

import shutil
import threading
from datetime import datetime
from pathlib import Path

from pyspark.errors import StreamingQueryException
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.streaming import StreamingQuery

from src.congestion.levels import CongestionThresholds
from src.congestion.training import load_thresholds
from src.models.registry import load_model
from src.models.training import REGRESSION_MODEL
from src.streaming.processor import (
    hourly_observations, read_observations, start_sink, window_statistics, with_predictions,
)
from src.streaming.simulator import drop_files, load_period
from src.utils.config import get_path, load_config
from src.utils.logging_config import get_logger

logger = get_logger("streaming")

RUN_PREFIX = "run_"
PREDICTIONS, STATISTICS = "predictions", "statistics"


def start_queries(
    spark: SparkSession, root: Path, model: PipelineModel, thresholds: CongestionThresholds
) -> list[StreamingQuery]:
    """Démarre les deux traitements sur le dossier surveillé."""
    settings = load_config()["streaming"]
    (root / "input").mkdir(parents=True, exist_ok=True)
    # Les micro-lots sont minuscules : peu de partitions suffisent.
    spark.conf.set("spark.sql.shuffle.partitions", settings["shuffle_partitions"])
    raw = read_observations(spark, root / "input")
    hourly = hourly_observations(raw, settings["watermark"])
    return [
        start_sink(with_predictions(hourly, model, thresholds), PREDICTIONS, root),
        start_sink(window_statistics(hourly, thresholds, settings["window"]), STATISTICS, root),
    ]


def _log_progress(query: StreamingQuery, last_batch: int) -> int:
    """Journalise les micro-lots terminés depuis le dernier appel.

    Un micro-lot peut publier des heures sans recevoir de lignes : Spark en lance
    un dès que l'avancée du watermark permet de clore des heures en attente.
    """
    for progress in query.recentProgress:
        if progress["batchId"] <= last_batch or not progress["stateOperators"]:
            continue
        received = progress["numInputRows"]
        # Une heure est publiée lorsqu'elle quitte l'état de l'agrégation.
        published = progress["stateOperators"][0]["numRowsRemoved"]
        if received or published:
            last_batch = progress["batchId"]
            logger.info(
                "Micro-lot %d : %d lignes reçues, %d heures publiées, watermark %s, %d ms",
                last_batch, received, published, progress["eventTime"].get("watermark", "-"),
                progress["durationMs"]["triggerExecution"],
            )
    return last_batch


def latest_run() -> Path | None:
    """Dossier de la démonstration la plus récente."""
    return max(get_path("stream").glob(f"{RUN_PREFIX}*"), default=None)


def new_run() -> Path:
    """Crée un dossier par démonstration et ne conserve que la précédente.

    L'interface peut encore lire la précédente au moment du démarrage : la
    supprimer tout de suite provoquerait une erreur de lecture.
    """
    previous_runs = sorted(get_path("stream").glob(f"{RUN_PREFIX}*"))
    for folder in previous_runs[:-1]:
        shutil.rmtree(folder, ignore_errors=True)
    root = get_path("stream") / f"{RUN_PREFIX}{datetime.now():%Y%m%d_%H%M%S_%f}"
    root.mkdir(parents=True)
    return root


def read_output(spark: SparkSession, name: str) -> DataFrame | None:
    """Lit un résultat du flux, même en cours d'exécution, ou None s'il n'existe pas encore.

    Spark consulte le journal du flux : les fichiers en cours d'écriture sont ignorés.
    """
    root = latest_run()
    if root is None or not (root / name / "_spark_metadata" / "0").is_file():
        return None
    return spark.read.parquet(str(root / name))


def _process_remaining(queries: list[StreamingQuery]) -> None:
    for query in queries:
        try:
            query.processAllAvailable()
        except StreamingQueryException:
            return  # l'erreur est relevée par _follow dans le fil principal


def _follow(worker: threading.Thread, queries: list[StreamingQuery], last_batch: int) -> int:
    """Journalise l'avancement tant que `worker` travaille, et relaie toute erreur du flux."""
    running = True
    while running:
        worker.join(timeout=1)
        running = worker.is_alive()
        for query in queries:
            if query.exception() is not None:
                raise query.exception()
        last_batch = _log_progress(queries[0], last_batch)
    return last_batch


def run_stream(
    spark: SparkSession, days: int | None = None, interval_seconds: float | None = None
) -> tuple[DataFrame, DataFrame]:
    """Simule le flux, le traite jusqu'à épuisement et retourne les deux résultats."""
    settings = load_config()["streaming"]
    root = new_run()
    model, thresholds = load_model(REGRESSION_MODEL), load_thresholds()
    period = load_period(spark, settings["start"], days or settings["days"])

    interval = settings["interval_seconds"] if interval_seconds is None else interval_seconds
    stop = threading.Event()
    producer = threading.Thread(
        target=drop_files,
        args=(period, root / "input", settings["hours_per_file"], interval, stop),
        daemon=True,
    )
    queries = start_queries(spark, root, model, thresholds)
    logger.info("Flux démarré : %d lignes brutes à recevoir", len(period))
    try:
        producer.start()
        last_batch = _follow(producer, queries, -1)
        # Le simulateur a terminé : on laisse les traitements finir les fichiers restants.
        drain = threading.Thread(target=_process_remaining, args=(queries,), daemon=True)
        drain.start()
        _follow(drain, queries, last_batch)
    finally:
        stop.set()
        for query in queries:
            query.stop()
        spark.conf.set(
            "spark.sql.shuffle.partitions", load_config()["spark"]["shuffle_partitions"]
        )

    predictions = read_output(spark, PREDICTIONS).orderBy("date_time")
    statistics = read_output(spark, STATISTICS).orderBy("debut")
    summary = predictions.agg(
        F.count("*").alias("hours"),
        F.avg(F.abs("ecart")).alias("mae"),
        F.count_if(F.col("niveau_observe") == "Élevée").alias("high"),
        F.avg((F.col("niveau_observe") == F.col("niveau_prevu")).cast("int")).alias("agreement"),
    ).first()
    logger.info(
        "Flux terminé : %d heures publiées, %d en congestion élevée, écart moyen %.0f véhicules/h, "
        "niveau prévu correct à %.0f %%",
        summary["hours"], summary["high"], summary["mae"], 100 * summary["agreement"],
    )
    return predictions, statistics
