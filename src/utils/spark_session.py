"""Création de la session Spark locale du projet."""

from collections.abc import Sequence

import pyarrow as pa
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.pandas.types import to_arrow_schema
from pyspark.sql.types import StructType

from src.utils.config import load_config
from src.utils.environment import prepare_environment
from src.utils.logging_config import get_logger

logger = get_logger("spark")


def get_spark(app_name: str | None = None) -> SparkSession:
    """Retourne la session Spark active, ou en crée une selon config.yaml."""
    prepare_environment()
    settings = load_config()["spark"]
    spark = (
        SparkSession.builder.appName(app_name or settings["app_name"])
        .master(settings["master"])
        .config("spark.driver.memory", settings["driver_memory"])
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", settings["shuffle_partitions"])
        .config("spark.sql.session.timeZone", settings["timezone"])
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(settings["log_level"])
    logger.info("Session Spark %s prête (%s)", spark.version, spark.sparkContext.master)
    return spark


def local_dataframe(spark: SparkSession, rows: Sequence[tuple], schema: StructType) -> DataFrame:
    """Crée un DataFrame à partir de quelques lignes Python, via Arrow.

    Avec une simple liste, Spark démarre un processus Python par partition, ce
    qui est très lent sous Windows. Une table Arrow est transmise directement à la JVM.
    """
    names = schema.fieldNames()
    records = [dict(zip(names, row, strict=True)) for row in rows]
    table = pa.Table.from_pylist(records, schema=to_arrow_schema(schema))
    return spark.createDataFrame(table, schema)
