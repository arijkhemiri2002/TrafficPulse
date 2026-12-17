"""Diagnostic : exécute réellement chaque capacité de Spark utilisée par le projet."""

import platform
import tempfile
from collections.abc import Callable
from pathlib import Path

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import LongType

from src.utils.environment import prepare_environment
from src.utils.logging_config import get_logger
from src.utils.spark_session import get_spark

logger = get_logger("diagnostic")


def check_dataframe(spark: SparkSession, _: Path) -> None:
    """Calcul distribué avec shuffle."""
    rows = spark.range(1000).groupBy((F.col("id") % 10).alias("k")).count().collect()
    assert len(rows) == 10 and all(row["count"] == 100 for row in rows)


def check_python_worker(spark: SparkSession, _: Path) -> None:
    """Communication entre la JVM et les processus Python."""
    double = F.udf(lambda value: value * 2, LongType())
    total = spark.range(100).select(double("id").alias("d")).agg(F.sum("d")).first()[0]
    assert total == 9900


def check_parquet(spark: SparkSession, workdir: Path) -> None:
    """Écriture et relecture sur disque (winutils et hadoop.dll sous Windows)."""
    target = str(workdir / "parquet")
    spark.range(50).write.mode("overwrite").parquet(target)
    assert spark.read.parquet(target).count() == 50


def check_ml_pipeline(spark: SparkSession, workdir: Path) -> None:
    """Entraînement, sauvegarde et rechargement d'un pipeline Spark ML."""
    data = spark.range(100).select(
        F.col("id").cast("double").alias("x"), (F.col("id") * 3.0 + 1).alias("label")
    )
    pipeline = Pipeline(
        stages=[VectorAssembler(inputCols=["x"], outputCol="features"), LinearRegression()]
    )
    target = str(workdir / "model")
    pipeline.fit(data).write().overwrite().save(target)
    prediction = PipelineModel.load(target).transform(data.filter("x = 10")).first()["prediction"]
    assert abs(prediction - 31.0) < 1e-3


def check_streaming(spark: SparkSession, workdir: Path) -> None:
    """Lecture de fichiers en continu avec checkpoint."""
    source = str(workdir / "stream_in")
    spark.range(20).write.mode("overwrite").parquet(source)
    query = (
        spark.readStream.schema("id LONG")
        .parquet(source)
        .writeStream.format("memory")
        .queryName("diagnostic_stream")
        .option("checkpointLocation", str(workdir / "checkpoint"))
        .trigger(availableNow=True)
        .start()
    )
    try:
        assert query.awaitTermination(90), "le flux ne s'est pas terminé en 90 s"
    finally:
        query.stop()
    assert spark.table("diagnostic_stream").count() == 20


CHECKS: dict[str, Callable[[SparkSession, Path], None]] = {
    "DataFrame et shuffle": check_dataframe,
    "Processus Python (UDF)": check_python_worker,
    "Lecture/ecriture Parquet": check_parquet,
    "Pipeline Spark ML": check_ml_pipeline,
    "Structured Streaming": check_streaming,
}


def run_diagnostics() -> bool:
    """Exécute toutes les vérifications et retourne True si elles réussissent toutes."""
    logger.info("Python %s sur %s", platform.python_version(), platform.platform())
    for name, value in prepare_environment().items():
        logger.info("%s = %s", name, value)

    spark = get_spark("TrafficPulse-diagnostic")
    java_version = spark.sparkContext._jvm.java.lang.System.getProperty("java.version")
    logger.info("Spark %s avec Java %s", spark.version, java_version)

    failures = 0
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for name, check in CHECKS.items():
                try:
                    check(spark, Path(tmp))
                    logger.info("[OK]    %s", name)
                except Exception:
                    failures += 1
                    logger.exception("[ECHEC] %s", name)
    finally:
        spark.stop()
    logger.info("Diagnostic : %d/%d vérifications réussies", len(CHECKS) - failures, len(CHECKS))
    return failures == 0
