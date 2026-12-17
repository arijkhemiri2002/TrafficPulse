"""Tests de l'entraînement, de l'évaluation, de la persistance et des prédictions."""

from datetime import datetime, timedelta

import pytest
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StructType

from src.models import registry, training
from src.models.definitions import build_estimator, parameter_grid
from src.models.evaluation import baseline_predictions, clip_prediction, errors_by, evaluate
from src.models.predict import INPUT_SCHEMA, InvalidSituationError, predict_one, predict_volume
from src.preprocessing.split import chronological_split
from src.utils.spark_session import local_dataframe

SCHEMA = StructType([*INPUT_SCHEMA.fields]).add("traffic_volume", IntegerType())
TINY_GRIDS = {
    "linear_regression": {"regParam": [1.0]},
    "gbt": {"maxIter": [5], "maxDepth": [3]},
}


@pytest.fixture(scope="module")
def split(spark):
    """Six semaines synthétiques : 5000 véhicules le jour, 500 la nuit."""
    start = datetime(2016, 3, 7)
    rows = []
    for index in range(24 * 42):
        when = start + timedelta(hours=index)
        weather = "Rain" if index % 5 == 0 else "Clear"
        volume = (5000 if 7 <= when.hour < 19 else 500) + index % 7
        rows.append((when, 280.0 + when.hour, 40.0, weather, volume))
    df = local_dataframe(spark, rows, SCHEMA).cache()
    return chronological_split(df, "2016-04-04", "2016-04-11")


@pytest.fixture(scope="module")
def candidates(split):
    return training.train_candidates(split, TINY_GRIDS)


def test_metrics_match_manual_computation(spark):
    schema = StructType().add("traffic_volume", IntegerType()).add("prediction", DoubleType())
    metrics = evaluate(local_dataframe(spark, [(100, 110.0), (200, 170.0)], schema))
    assert metrics["mae"] == pytest.approx(20)
    assert metrics["rmse"] == pytest.approx(500**0.5)
    assert metrics["r2"] == pytest.approx(1 - 1000 / 5000)


def test_parameter_grid_and_seed():
    assert len(list(parameter_grid({"a": [1, 2], "b": [3, 4, 5]}))) == 6


def test_estimator_uses_project_seed(spark):
    estimator = build_estimator("random_forest", {"numTrees": 3})
    assert (estimator.getSeed(), estimator.getNumTrees()) == (42, 3)


def test_baseline_only_uses_train(split):
    changed = split.validation.withColumn("traffic_volume", F.lit(0))
    original = baseline_predictions(split.train, split.validation).agg(F.sum("prediction")).first()[0]
    assert baseline_predictions(split.train, changed).agg(F.sum("prediction")).first()[0] == (
        pytest.approx(original)
    )


def test_candidates_learn_and_best_is_selected(candidates):
    assert {candidate.name for candidate in candidates} == set(TINY_GRIDS)
    assert all(candidate.metrics["r2"] > 0.9 for candidate in candidates)
    best = training.select_best(candidates, "rmse")
    assert best.metrics["rmse"] == min(candidate.metrics["rmse"] for candidate in candidates)
    best = training.select_best(candidates, "r2")
    assert best.metrics["r2"] == max(candidate.metrics["r2"] for candidate in candidates)


def test_feature_importance_sums_to_one(candidates, split):
    by_name = {candidate.name: candidate.model for candidate in candidates}
    table = training.feature_importance(by_name["gbt"], split.train.limit(1))
    assert table["importance"].sum() == pytest.approx(1)
    assert table.iloc[0]["variable"] in ("hour", "temp_imputed")
    assert training.feature_importance(by_name["linear_regression"], split.train) is None


def test_save_reload_gives_same_predictions(spark, candidates, split, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "get_path", lambda key: tmp_path)
    for candidate in candidates:
        registry.save_model(candidate.model, candidate.name, {"model": candidate.name})
        reloaded = registry.load_model(candidate.name)
        expected = predict_volume(candidate.model, split.test).orderBy("date_time").toPandas()
        actual = predict_volume(reloaded, split.test).orderBy("date_time").toPandas()
        assert actual["prediction"].tolist() == pytest.approx(expected["prediction"].tolist())
        assert registry.load_metadata(candidate.name)["model"] == candidate.name


def test_missing_model_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "get_path", lambda key: tmp_path)
    with pytest.raises(registry.ModelNotFoundError, match="main.py train"):
        registry.load_model("absent")


def test_predict_one_follows_hour_and_rejects_invalid_input(spark, candidates):
    model = candidates[0].model
    day = predict_one(spark, model, datetime(2020, 6, 2, 12), 15, 40, "Clear")
    night = predict_one(spark, model, datetime(2020, 6, 2, 2), 15, 40, "Clear")
    assert day > 4000 > 1500 > night >= 0
    for temp, clouds, weather in ((15, 40, "Soleil"), (15, 140, "Clear"), (200, 40, "Clear")):
        with pytest.raises(InvalidSituationError):
            predict_one(spark, model, datetime(2020, 6, 2, 12), temp, clouds, weather)


def test_negative_predictions_are_clipped_and_errors_grouped(spark):
    schema = (
        StructType()
        .add("hour", IntegerType())
        .add("traffic_volume", IntegerType())
        .add("prediction", DoubleType())
    )
    df = clip_prediction(local_dataframe(spark, [(1, 10, -50.0), (2, 100, 130.0)], schema))
    rows = errors_by(df, "hour").collect()
    assert [(row["mae"], row["biais"]) for row in rows] == [(10.0, -10.0), (30.0, 30.0)]
