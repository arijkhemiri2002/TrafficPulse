"""Découpage chronologique Train / Validation / Test."""

from typing import NamedTuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.utils.config import load_config


class Split(NamedTuple):
    train: DataFrame
    validation: DataFrame
    test: DataFrame


def chronological_split(
    df: DataFrame, validation_start: str | None = None, test_start: str | None = None
) -> Split:
    """Sépare les données par dates : le futur n'est jamais visible à l'entraînement.

    Un tirage aléatoire placerait des heures voisines, donc très corrélées, dans
    le train et le test, ce qui donnerait des scores trop optimistes.
    """
    settings = load_config()["split"]
    first = validation_start or settings["validation_start"]
    second = test_start or settings["test_start"]
    if first >= second:
        raise ValueError(f"validation_start ({first}) doit précéder test_start ({second})")
    start_validation = F.lit(first).cast("timestamp_ntz")
    start_test = F.lit(second).cast("timestamp_ntz")
    date = F.col("date_time")
    return Split(
        train=df.filter(date < start_validation),
        validation=df.filter((date >= start_validation) & (date < start_test)),
        test=df.filter(date >= start_test),
    )
