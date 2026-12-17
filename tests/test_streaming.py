"""Tests du simulateur et du traitement Structured Streaming."""

import time
from datetime import datetime, timedelta

import pandas as pd
import pytest
from pyspark.ml import PipelineModel

from src.congestion.levels import CongestionThresholds
from src.data.download import dataset_path
from src.data.loader import RAW_SCHEMA
from src.models.definitions import build_estimator
from src.models.predict import predict_volume
from src.preprocessing.cleaning import clean
from src.preprocessing.pipeline import preprocessing_pipeline
from src.streaming import run as streaming
from src.streaming.simulator import drop_files, load_period
from src.utils.spark_session import local_dataframe

START = datetime(2018, 7, 2)
THRESHOLDS = CongestionThresholds(moderate=1000.0, high=2000.0)


def raw_row(hour, volume=None, weather="Clear"):
    when = START + timedelta(hours=hour)
    return ("None", 290.0, 0.0, 0.0, 20, weather, weather.lower(), when, volume or 100 + 100 * when.hour)


def frame(rows):
    return pd.DataFrame(rows, columns=RAW_SCHEMA.fieldNames())


@pytest.fixture(scope="module")
def history(spark):
    return clean(local_dataframe(spark, [raw_row(hour) for hour in range(-240, 0)], RAW_SCHEMA))


@pytest.fixture(scope="module")
def model(history):
    preprocessing = preprocessing_pipeline("tree").fit(history)
    estimator = build_estimator("random_forest", {"numTrees": 5, "maxDepth": 6})
    return PipelineModel(
        stages=[*preprocessing.stages, estimator.fit(preprocessing.transform(history))]
    )


def process(spark, root, model):
    """Traite tous les fichiers présents, puis arrête les flux."""
    queries = streaming.start_queries(spark, root, model, THRESHOLDS)
    try:
        for query in queries:
            query.processAllAvailable()
    finally:
        for query in queries:
            query.stop()
    predictions = spark.read.parquet(str(root / streaming.PREDICTIONS))
    statistics = spark.read.parquet(str(root / streaming.STATISTICS))
    return predictions.orderBy("date_time").toPandas(), statistics.orderBy("debut").toPandas()


def test_simulator_writes_complete_ordered_files(tmp_path):
    count = drop_files(frame([raw_row(hour) for hour in range(24)]), tmp_path, 6, 0)
    files = sorted(tmp_path.iterdir(), key=lambda path: path.stat().st_mtime_ns)
    assert count == 4
    assert [path.name for path in files] == [
        f"trafic_20180702_{hour:02d}h.csv" for hour in (0, 6, 12, 18)
    ]
    assert sum(len(pd.read_csv(path)) for path in files) == 24


def test_period_has_exact_local_bounds(spark):
    if not dataset_path().is_file():
        pytest.skip("dataset absent : python main.py download")
    dates = load_period(spark, "2018-07-01", 2)["date_time"]
    assert dates.min() == pd.Timestamp("2018-07-01 00:00")
    assert dates.max() == pd.Timestamp("2018-07-02 23:00")


def test_stream_matches_batch_and_resumes_without_duplicates(spark, tmp_path, model):
    rows = [raw_row(hour) for hour in range(48)]
    rows.insert(9, raw_row(8, weather="Rain"))  # seconde condition météo pour 8 h
    inputs = tmp_path / "input"

    drop_files(frame(rows[:25]), inputs, 6, 0)
    first, _ = process(spark, tmp_path, model)
    with (inputs / "illisible.csv").open("w", encoding="utf-8") as file:
        file.write(",".join(RAW_SCHEMA.fieldNames()) + "\nNone,x,x,x,x,Clear,clear,pas une date,abc\n")
    drop_files(frame(rows[25:]), inputs, 6, 0)
    predictions, statistics = process(spark, tmp_path, model)

    # Reprise depuis le checkpoint : une seule ligne par heure, sans trou.
    assert 0 < len(first) < len(predictions)
    expected_hours = pd.date_range(START, periods=len(predictions), freq="h")
    assert predictions["date_time"].tolist() == expected_hours.tolist()
    assert predictions.loc[8, "weather_main"] == "Rain"

    batch = predict_volume(model, clean(local_dataframe(spark, rows, RAW_SCHEMA)))
    batch = batch.orderBy("date_time").toPandas().head(len(predictions))
    assert predictions["volume_prevu"].tolist() == batch["prediction"].round().astype(int).tolist()
    assert (predictions["ecart"] == predictions["volume_observe"] - predictions["volume_prevu"]).all()

    evening = statistics.set_index("debut").loc[START + timedelta(hours=18)]
    assert evening["heures"] == 6
    assert evening["volume_moyen"] == 2150
    assert evening["volume_max"] == 2400
    assert evening["heures_congestion_elevee"] == 4  # de 20 h à 23 h


def test_late_data_is_ignored(spark, tmp_path, model):
    inputs = tmp_path / "input"
    drop_files(frame([raw_row(hour) for hour in range(24)]), inputs, 12, 0)
    late = frame([raw_row(1, volume=9999)])
    late.to_csv(inputs / "retard.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    predictions, _ = process(spark, tmp_path, model)
    assert 9999 not in predictions["volume_observe"].tolist()
    assert predictions["date_time"].is_unique


def test_new_run_keeps_only_the_previous_one(tmp_path, monkeypatch):
    monkeypatch.setattr(streaming, "get_path", lambda key: tmp_path)
    assert streaming.latest_run() is None
    runs = []
    for _ in range(3):
        runs.append(streaming.new_run())
        time.sleep(0.05)  # les dossiers sont nommés d'après l'heure de création
    assert streaming.latest_run() == runs[-1]
    assert sorted(tmp_path.iterdir()) == runs[1:]
