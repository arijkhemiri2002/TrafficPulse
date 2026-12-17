"""Entraînement, sélection sur la validation et évaluation finale sur le test."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd
import pyspark
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession

from src.models.definitions import MODELS, build_estimator, parameter_grid
from src.models.evaluation import baseline_predictions, clip_prediction, errors_by, evaluate
from src.models.registry import save_model
from src.preprocessing.pipeline import FEATURES, INPUT_COLUMNS, TARGET, preprocessing_pipeline
from src.preprocessing.run import load_clean
from src.preprocessing.split import Split, chronological_split
from src.utils.config import get_path, load_config
from src.utils.logging_config import get_logger

logger = get_logger("models.training")

REGRESSION_MODEL = "traffic_regression"
BASELINE_LABEL = "Référence : moyenne par heure"


@dataclass
class Candidate:
    """Un modèle entraîné et ses scores de validation."""

    name: str
    params: dict[str, Any]
    model: PipelineModel
    metrics: dict[str, float]
    seconds: float

    def as_row(self) -> dict[str, Any]:
        params = ", ".join(f"{key}={value}" for key, value in self.params.items())
        row = {"modele": MODELS[self.name].label, "parametres": params}
        return row | self.metrics | {"duree_s": self.seconds}


def score_regression(predictions: DataFrame) -> dict[str, float]:
    return evaluate(clip_prediction(predictions))


def train_candidates(
    split: Split,
    grids: dict[str, dict[str, list[Any]]],
    score: Callable[[DataFrame], dict[str, float]] = score_regression,
) -> list[Candidate]:
    """Entraîne chaque combinaison sur le train et la note sur la validation.

    Le preprocessing est ajusté une seule fois par famille, sur le train.
    """
    candidates = []
    for family in dict.fromkeys(MODELS[name].family for name in grids):
        preprocessing = preprocessing_pipeline(family).fit(split.train)
        targets = {MODELS[name].target for name in grids}
        train = preprocessing.transform(split.train).select(FEATURES, *targets).cache()
        validation = preprocessing.transform(split.validation).select(FEATURES, *targets).cache()
        for name, grid in grids.items():
            if MODELS[name].family != family:
                continue
            for params in parameter_grid(grid):
                start = time.perf_counter()
                fitted = build_estimator(name, params).fit(train)
                seconds = time.perf_counter() - start
                metrics = score(fitted.transform(validation))
                logger.info(
                    "%s %s -> %s (%.0f s)", name, params,
                    " | ".join(f"{key} {value:.4g}" for key, value in metrics.items()), seconds,
                )
                full = PipelineModel(stages=[*preprocessing.stages, fitted])
                candidates.append(Candidate(name, params, full, metrics, seconds))
        train.unpersist()
        validation.unpersist()
    return candidates


def select_best(candidates: list[Candidate], metric: str) -> Candidate:
    """Retient le meilleur candidat : erreur minimale, ou score maximal."""
    sign = 1 if metric in ("mae", "rmse") else -1
    return min(candidates, key=lambda candidate: sign * candidate.metrics[metric])


def feature_importance(model: PipelineModel, sample: DataFrame) -> pd.DataFrame | None:
    """Importance des variables d'un modèle à arbres, modalités météo regroupées."""
    regressor = model.stages[-1]
    if not hasattr(regressor, "featureImportances"):
        return None
    attributes = model.transform(sample).schema[FEATURES].metadata["ml_attr"]["attrs"]
    names = {item["idx"]: item["name"] for group in attributes.values() for item in group}
    table = pd.DataFrame(
        {
            "variable": [names[index].split("_vec")[0] for index in range(len(names))],
            "importance": regressor.featureImportances.toArray(),
        }
    )
    grouped = table.groupby("variable", as_index=False)["importance"].sum()
    return grouped.sort_values("importance", ascending=False)


def save_table(table: pd.DataFrame, name: str) -> None:
    get_path("tables").mkdir(parents=True, exist_ok=True)
    table.to_csv(get_path("tables") / f"{name}.csv", index=False, float_format="%.4f")


def run_training(spark: SparkSession) -> dict[str, Any]:
    """Déroule le protocole complet et enregistre le modèle retenu."""
    settings = load_config()["models"]
    split = Split(*(part.cache() for part in chronological_split(load_clean(spark))))

    baseline_validation = evaluate(baseline_predictions(split.train, split.validation))
    candidates = train_candidates(split, settings["candidates"])
    best = select_best(candidates, settings["selection_metric"])
    logger.info("Modèle retenu sur la validation : %s %s", best.name, best.params)

    rows = [{"modele": BASELINE_LABEL, "parametres": ""} | baseline_validation]
    comparison = pd.DataFrame(rows + [candidate.as_row() for candidate in candidates])
    save_table(comparison, "modeles_validation")

    # Le test n'est utilisé qu'ici, une fois le choix définitivement arrêté.
    predictions = clip_prediction(best.model.transform(split.test)).cache()
    test_metrics = evaluate(predictions)
    baseline_test = evaluate(baseline_predictions(split.train, split.test))
    final = pd.DataFrame(
        [
            {"modele": BASELINE_LABEL} | baseline_test,
            {"modele": MODELS[best.name].label} | test_metrics,
        ]
    )
    save_table(final, "modeles_test")
    logger.info("Test : %s (référence : %s)", test_metrics, baseline_test)

    for column in ("hour", "day_of_week", "month", "is_holiday", "weather_main"):
        save_table(errors_by(predictions, column).toPandas(), f"erreurs_{column}")
    importance = feature_importance(best.model, split.train.limit(1))
    if importance is None:
        (get_path("tables") / "importance_variables.csv").unlink(missing_ok=True)
    else:
        save_table(importance, "importance_variables")
    columns = ["date_time", TARGET, "prediction"]
    save_table(predictions.select(columns).orderBy("date_time").toPandas(), "predictions_test")

    metadata = {
        "model": best.name,
        "label": MODELS[best.name].label,
        "params": best.params,
        "input_columns": list(INPUT_COLUMNS),
        "target": TARGET,
        "split": load_config()["split"],
        "validation_metrics": best.metrics,
        "test_metrics": test_metrics,
        "baseline_test_metrics": baseline_test,
        "spark_version": pyspark.__version__,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    path = save_model(best.model, REGRESSION_MODEL, metadata)
    logger.info("Modèle enregistré : %s", path)
    return metadata
