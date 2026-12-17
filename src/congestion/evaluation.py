"""Métriques de classification calculées à partir de la matrice de confusion."""

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame

from src.congestion.levels import LEVEL_INDEX, LEVELS


def confusion_matrix(
    predictions: DataFrame, predicted: str = "prediction", actual: str = LEVEL_INDEX
) -> np.ndarray:
    """Matrice 3 x 3 : niveaux réels en lignes, niveaux prédits en colonnes."""
    matrix = np.zeros((len(LEVELS), len(LEVELS)), dtype=int)
    for row in predictions.groupBy(actual, predicted).count().collect():
        matrix[int(row[actual]), int(row[predicted])] = row["count"]
    return matrix


def per_level_metrics(matrix: np.ndarray) -> pd.DataFrame:
    """Precision, recall et F1-score de chaque niveau (0 si non défini)."""
    correct = np.diag(matrix).astype(float)
    predicted, actual = matrix.sum(axis=0), matrix.sum(axis=1)
    precision = np.divide(correct, predicted, out=np.zeros(len(LEVELS)), where=predicted > 0)
    recall = np.divide(correct, actual, out=np.zeros(len(LEVELS)), where=actual > 0)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros(len(LEVELS)), where=total > 0)
    return pd.DataFrame(
        {"niveau": LEVELS, "precision": precision, "recall": recall, "f1": f1, "heures": actual}
    )


def summary_metrics(matrix: np.ndarray) -> dict[str, float]:
    """Accuracy et moyennes macro : chaque niveau compte autant, quel que soit son effectif."""
    levels = per_level_metrics(matrix)
    macro = {name: float(levels[name].mean()) for name in ("precision", "recall", "f1")}
    return {"accuracy": float(np.trace(matrix) / matrix.sum())} | macro


def evaluate_levels(predictions: DataFrame) -> dict[str, float]:
    return summary_metrics(confusion_matrix(predictions))
