"""Modèles candidats (régression et classification) et grilles d'hyperparamètres."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from typing import Any

from pyspark.ml import Estimator
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor

from src.congestion.levels import LEVEL_INDEX
from src.preprocessing.pipeline import FEATURES, TARGET, ModelFamily
from src.utils.config import load_config


@dataclass(frozen=True)
class ModelSpec:
    label: str
    family: ModelFamily
    estimator: type[Estimator]
    target: str


MODELS: dict[str, ModelSpec] = {
    "linear_regression": ModelSpec("Linear Regression", "linear", LinearRegression, TARGET),
    "random_forest": ModelSpec("Random Forest", "tree", RandomForestRegressor, TARGET),
    "gbt": ModelSpec("Gradient-Boosted Trees", "tree", GBTRegressor, TARGET),
    "logistic_regression": ModelSpec(
        "Logistic Regression", "linear", LogisticRegression, LEVEL_INDEX
    ),
    # GBTClassifier n'est pas proposé : dans Spark ML, il se limite à deux classes.
    "random_forest_classifier": ModelSpec(
        "Random Forest Classifier", "tree", RandomForestClassifier, LEVEL_INDEX
    ),
}


def parameter_grid(grid: dict[str, list[Any]]) -> Iterator[dict[str, Any]]:
    """Produit toutes les combinaisons d'une grille."""
    for values in product(*grid.values()):
        yield dict(zip(grid, values))


def build_estimator(name: str, params: dict[str, Any]) -> Estimator:
    """Instancie un modèle avec la graine du projet, pour des résultats reproductibles."""
    spec = MODELS[name]
    estimator = spec.estimator(featuresCol=FEATURES, labelCol=spec.target, **params)
    if estimator.hasParam("seed"):
        estimator = estimator.copy({estimator.getParam("seed"): load_config()["project"]["seed"]})
    return estimator
