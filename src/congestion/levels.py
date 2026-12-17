"""Niveaux de congestion définis par des seuils de volume."""

from dataclasses import dataclass

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from src.preprocessing.pipeline import TARGET
from src.utils.config import load_config

LEVELS = ("Faible", "Modérée", "Élevée")
# Indice du niveau réel : 0 = Faible, 1 = Modérée, 2 = Élevée.
LEVEL_INDEX = "congestion_index"


@dataclass(frozen=True)
class CongestionThresholds:
    """Bornes en véhicules par heure : Faible <= moderate < Modérée <= high < Élevée."""

    moderate: float
    high: float

    def __post_init__(self) -> None:
        if not 0 <= self.moderate < self.high:
            raise ValueError(f"Seuils incohérents : {self.moderate} et {self.high}")

    def index(self, volume: str) -> Column:
        """Expression Spark donnant l'indice du niveau (null si le volume est null)."""
        column = F.col(volume)
        return (
            F.when(column <= self.moderate, 0.0)
            .when(column <= self.high, 1.0)
            .when(column > self.high, 2.0)
        )

    def label_of(self, volume: float) -> str:
        """Niveau d'un volume unique."""
        return LEVELS[int(volume > self.moderate) + int(volume > self.high)]


def fit_thresholds(train: DataFrame) -> CongestionThresholds:
    """Calcule les seuils sur le train : validation et test n'interviennent pas."""
    quantiles = load_config()["congestion"]["quantiles"]
    values = train.agg(*(F.percentile(TARGET, F.lit(q)) for q in quantiles)).first()
    return CongestionThresholds(*values)


def level_name(index: Column) -> Column:
    """Convertit un indice de niveau en libellé (null si l'indice est null)."""
    return F.coalesce(*(F.when(index == i, F.lit(name)) for i, name in enumerate(LEVELS)))
