"""Comparaison de deux approches de catégorisation de la congestion.

- Par régression : le volume prédit par le modèle de la phase précédente est
  comparé aux seuils. C'est l'approche retenue et utilisée par l'application.
- Par classification : un modèle apprend directement le niveau de congestion.

Les deux approches obtiennent le même F1-score sur la validation. La première
est préférée : un seul modèle à maintenir, un niveau toujours cohérent avec le
volume affiché, et des seuils modifiables sans réentraînement.
"""

from dataclasses import asdict
from datetime import datetime

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.congestion.evaluation import confusion_matrix, evaluate_levels, per_level_metrics
from src.congestion.levels import LEVEL_INDEX, LEVELS, CongestionThresholds, fit_thresholds
from src.models.evaluation import PREDICTION, baseline_predictions
from src.models.predict import predict_volume
from src.models.registry import load_metadata, load_model, save_metadata
from src.models.training import (
    BASELINE_LABEL, REGRESSION_MODEL, Candidate, save_table, select_best, train_candidates,
)
from src.preprocessing.pipeline import TARGET
from src.preprocessing.run import load_clean
from src.preprocessing.split import Split, chronological_split
from src.utils.config import load_config
from src.utils.logging_config import get_logger

logger = get_logger("congestion.training")

REGRESSION_LABEL = "Volume prédit + seuils"
CONGESTION_MODEL = "congestion"


def to_levels(predictions: DataFrame, thresholds: CongestionThresholds) -> DataFrame:
    """Remplace un volume prédit par l'indice du niveau correspondant."""
    return predictions.withColumn(PREDICTION, thresholds.index(PREDICTION))


def labelled_split(df: DataFrame) -> tuple[Split, CongestionThresholds]:
    """Découpe les données et ajoute le niveau réel, avec les seuils du train."""
    split = chronological_split(df)
    thresholds = fit_thresholds(split.train)
    parts = (part.withColumn(LEVEL_INDEX, thresholds.index(TARGET)).cache() for part in split)
    return Split(*parts), thresholds


def compare_on_validation(
    split: Split, thresholds: CongestionThresholds, regression: PipelineModel
) -> tuple[pd.DataFrame, Candidate]:
    """Note les deux approches et la référence naïve sur la validation."""
    settings = load_config()["congestion"]
    baseline = to_levels(baseline_predictions(split.train, split.validation), thresholds)
    by_volume = to_levels(predict_volume(regression, split.validation), thresholds)
    rows = [
        {"modele": BASELINE_LABEL, "parametres": ""} | evaluate_levels(baseline),
        {"modele": REGRESSION_LABEL, "parametres": ""} | evaluate_levels(by_volume),
    ]
    candidates = train_candidates(split, settings["candidates"], score=evaluate_levels)
    table = pd.DataFrame(rows + [candidate.as_row() for candidate in candidates])
    return table, select_best(candidates, settings["selection_metric"])


def load_thresholds() -> CongestionThresholds:
    """Recharge les seuils enregistrés par `python main.py train-congestion`."""
    return CongestionThresholds(**load_metadata(CONGESTION_MODEL)["thresholds"])


def _matrix_table(matrix: np.ndarray) -> pd.DataFrame:
    table = pd.DataFrame(matrix, columns=LEVELS)
    table.insert(0, "niveau_reel", LEVELS)
    return table


def share_of_borderline_errors(levels: DataFrame, thresholds: CongestionThresholds) -> float:
    """Part des erreurs dont le volume réel est à moins de 10 % d'un seuil."""
    near = [
        F.abs(F.col(TARGET) - limit) <= 0.1 * limit
        for limit in (thresholds.moderate, thresholds.high)
    ]
    errors = levels.filter(F.col(PREDICTION) != F.col(LEVEL_INDEX))
    return float(errors.agg(F.avg((near[0] | near[1]).cast("int"))).first()[0] or 0.0)


def run_congestion(spark: SparkSession) -> dict:
    """Compare les approches, évalue sur le test et enregistre les seuils."""
    regression = load_model(REGRESSION_MODEL)
    split, thresholds = labelled_split(load_clean(spark))
    logger.info("Seuils calculés sur le train : %s", thresholds)

    validation, classifier = compare_on_validation(split, thresholds, regression)
    save_table(validation, "congestion_validation")

    # Le test est consulté après le choix de l'approche, fait sur la validation.
    by_volume = to_levels(predict_volume(regression, split.test), thresholds).cache()
    by_classifier = classifier.model.transform(split.test).cache()
    baseline = to_levels(baseline_predictions(split.train, split.test), thresholds)
    label = classifier.as_row()["modele"]
    results = pd.DataFrame(
        [
            {"modele": BASELINE_LABEL} | evaluate_levels(baseline),
            {"modele": label} | evaluate_levels(by_classifier),
            {"modele": REGRESSION_LABEL} | evaluate_levels(by_volume),
        ]
    )
    save_table(results, "congestion_test")

    matrix = confusion_matrix(by_volume)
    save_table(per_level_metrics(matrix), "congestion_par_niveau")
    save_table(_matrix_table(matrix), "confusion_volume_seuils")
    save_table(_matrix_table(confusion_matrix(by_classifier)), "confusion_classifieur")
    by_hour = split.train.groupBy(F.hour("date_time").alias("hour")).agg(
        *(F.avg((F.col(LEVEL_INDEX) == i).cast("int")).alias(name) for i, name in enumerate(LEVELS))
    )
    save_table(by_hour.orderBy("hour").toPandas(), "niveaux_par_heure")

    metadata = {
        "method": REGRESSION_LABEL,
        "regression_model": REGRESSION_MODEL,
        "levels": list(LEVELS),
        "thresholds": asdict(thresholds),
        "quantiles": load_config()["congestion"]["quantiles"],
        "test_metrics": evaluate_levels(by_volume),
        "borderline_error_share": share_of_borderline_errors(by_volume, thresholds),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_metadata(CONGESTION_MODEL, metadata)
    logger.info("Test : %s", metadata["test_metrics"])
    return metadata
