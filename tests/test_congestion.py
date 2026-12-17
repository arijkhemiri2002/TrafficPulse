"""Tests des seuils, de la catégorisation et de l'évaluation de la congestion."""

from datetime import datetime, timedelta

import numpy as np
import pytest
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StructType

from src.congestion import training
from src.congestion.evaluation import confusion_matrix, per_level_metrics, summary_metrics
from src.congestion.levels import LEVEL_INDEX, LEVELS, CongestionThresholds, fit_thresholds, level_name
from src.models import registry
from src.models.predict import INPUT_SCHEMA
from src.models.training import train_candidates
from src.utils.spark_session import local_dataframe

THRESHOLDS = CongestionThresholds(moderate=1000.0, high=2000.0)
PAIRS = StructType().add(LEVEL_INDEX, DoubleType()).add("prediction", DoubleType())
OBSERVATIONS = StructType([*INPUT_SCHEMA.fields]).add("traffic_volume", IntegerType())


@pytest.fixture(scope="module")
def observations(spark):
    """Deux ans autour des dates de découpage ; volume déterminé par l'heure."""
    rows = []
    for start in (datetime(2016, 9, 1), datetime(2016, 10, 1), datetime(2017, 10, 1)):
        for index in range(24 * 14):
            when = start + timedelta(hours=index)
            rows.append((when, 280.0, 40.0, "Clear", 200 * when.hour))
    return local_dataframe(spark, rows, OBSERVATIONS)


def test_levels_at_boundaries(spark):
    volumes = [(0,), (1000,), (1001,), (2000,), (2001,), (None,)]
    df = local_dataframe(spark, volumes, StructType().add("volume", IntegerType()))
    rows = df.select("volume", level_name(THRESHOLDS.index("volume")).alias("level")).collect()
    expected = ["Faible", "Faible", "Modérée", "Modérée", "Élevée", None]
    assert [row["level"] for row in rows] == expected
    assert [THRESHOLDS.label_of(volume) for (volume,) in volumes[:-1]] == expected[:-1]


def test_incoherent_thresholds_are_rejected():
    with pytest.raises(ValueError):
        CongestionThresholds(moderate=2000, high=1000)


def test_thresholds_only_depend_on_train(observations):
    _, reference = training.labelled_split(observations)
    future = F.col("date_time") >= F.lit("2016-10-01").cast("timestamp_ntz")
    changed = observations.withColumn(
        "traffic_volume", F.when(future, 99999).otherwise(F.col("traffic_volume"))
    )
    _, thresholds = training.labelled_split(changed)
    assert thresholds == reference == fit_thresholds(
        observations.filter(~future)
    )


def test_metrics_match_spark_evaluator(spark):
    pairs = [(0, 0), (0, 0), (0, 1), (1, 1), (1, 2), (1, 0), (2, 2), (2, 2), (2, 2), (2, 1)]
    df = local_dataframe(spark, [(float(a), float(p)) for a, p in pairs], PAIRS)
    matrix = confusion_matrix(df)
    assert matrix.tolist() == [[2, 1, 0], [1, 1, 1], [0, 1, 3]]
    evaluator = MulticlassClassificationEvaluator(labelCol=LEVEL_INDEX)
    levels = per_level_metrics(matrix)
    names = {"precision": "precisionByLabel", "recall": "recallByLabel", "f1": "fMeasureByLabel"}
    for index in range(len(LEVELS)):
        for column, metric in names.items():
            value = evaluator.setMetricName(metric).setMetricLabel(float(index)).evaluate(df)
            assert levels.loc[index, column] == pytest.approx(value)
    accuracy = evaluator.setMetricName("accuracy").evaluate(df)
    assert summary_metrics(matrix)["accuracy"] == pytest.approx(accuracy)


def test_metrics_are_defined_when_a_level_is_never_predicted():
    levels = per_level_metrics(np.array([[5, 0, 0], [3, 0, 0], [0, 0, 2]]))
    assert levels.loc[1, ["precision", "recall", "f1"]].tolist() == [0, 0, 0]


def test_classifier_learns_levels(observations):
    split, _ = training.labelled_split(observations)
    grids = {"random_forest_classifier": {"numTrees": [5], "maxDepth": [6]}}
    (candidate,) = train_candidates(split, grids, score=training.evaluate_levels)
    assert candidate.metrics["f1"] > 0.9
    assert training.evaluate_levels(candidate.model.transform(split.test))["f1"] > 0.9


def test_thresholds_are_saved_and_reloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "get_path", lambda key: tmp_path)
    with pytest.raises(registry.ModelNotFoundError):
        training.load_thresholds()
    content = {"thresholds": {"moderate": 1000.0, "high": 2000.0}}
    registry.save_metadata(training.CONGESTION_MODEL, content)
    assert training.load_thresholds() == THRESHOLDS
