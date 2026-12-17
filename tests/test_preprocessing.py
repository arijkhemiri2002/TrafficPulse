"""Tests du nettoyage, du découpage, du calendrier et du pipeline de features."""

from datetime import date, datetime

import pytest
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from src.data.download import dataset_path
from src.data.loader import RAW_SCHEMA, load_raw
from src.features.holidays import holiday_calendar, holidays_of_year
from src.features.temporal import temporal_transformer
from src.preprocessing.cleaning import clean
from src.preprocessing.pipeline import INPUT_COLUMNS, preprocessing_pipeline
from src.preprocessing.split import chronological_split
from src.utils.spark_session import local_dataframe


def raw_row(when, volume=1000, temp=280.0, rain=0.0, main="Clear", description="sky is clear"):
    return ("None", temp, rain, 0.0, 10, main, description, when, volume)


@pytest.fixture
def make_raw(spark):
    return lambda *rows: local_dataframe(spark, rows, RAW_SCHEMA)


def test_clean_keeps_one_row_per_hour_with_most_severe_weather(make_raw):
    when = datetime(2016, 1, 1, 8)
    df = clean(
        make_raw(
            raw_row(when, main="Clouds", description="few clouds"),
            raw_row(when, main="Snow", description="light snow"),
            raw_row(when, main="Mist", description="mist"),
            raw_row(when, main="Mist", description="mist"),
        )
    )
    rows = df.collect()
    assert len(rows) == 1
    assert (rows[0]["weather_main"], rows[0]["weather_description"]) == ("Snow", "light snow")
    assert rows[0]["traffic_volume"] == 1000


def test_clean_turns_impossible_measures_into_null(make_raw):
    row = clean(make_raw(raw_row(datetime(2014, 1, 31, 3), temp=0.0, rain=9831.3))).first()
    assert row["temp"] is None and row["rain_1h"] is None


def test_split_is_chronological_and_complete(make_raw):
    df = make_raw(*(raw_row(datetime(2016, month, 1)) for month in range(1, 13)))
    parts = chronological_split(df, "2016-06-01", "2016-10-01")
    assert [part.count() for part in parts] == [5, 4, 3]
    limits = [part.agg(F.min("date_time"), F.max("date_time")).first() for part in parts]
    assert limits[0][1] < limits[1][0] and limits[1][1] < limits[2][0]
    with pytest.raises(ValueError):
        chronological_split(df, "2017-01-01", "2016-01-01")


def test_holiday_calendar_observed_dates():
    assert holidays_of_year(2015)[date(2015, 7, 3)] == "Independence Day"
    assert holidays_of_year(2016)[date(2016, 12, 26)] == "Christmas Day"
    assert holidays_of_year(2018)[date(2018, 5, 28)] == "Memorial Day"


def test_holiday_calendar_matches_official_dataset(spark):
    if not dataset_path().is_file():
        pytest.skip("dataset absent : python main.py download")
    rows = (
        load_raw(spark)
        .filter("holiday NOT IN ('None', 'State Fair')")
        .select(F.to_date("date_time").alias("d"), "holiday")
        .distinct()
        .collect()
    )
    calendar = holiday_calendar()
    assert len(rows) == 48
    assert all(calendar.get(row["d"]) == row["holiday"] for row in rows)


def test_temporal_features(make_raw):
    df = make_raw(
        raw_row(datetime(2018, 7, 4, 17)),  # mercredi férié
        raw_row(datetime(2018, 7, 7, 8)),  # samedi
        raw_row(datetime(2018, 1, 9, 8)),  # mardi ordinaire
    )
    names = ["hour", "month", "day_of_week", "is_weekend", "is_holiday", "hour_profile", "season"]
    result = temporal_transformer().transform(df).select(names).collect()
    assert [tuple(row) for row in result] == [
        (17, 7, 3, 0, 1, 41, "Été"),
        (8, 7, 6, 1, 0, 32, "Été"),
        (8, 1, 2, 0, 0, 8, "Hiver"),
    ]


@pytest.mark.parametrize("family", ["linear", "tree"])
def test_pipeline_fits_on_train_only_and_survives_reload(make_raw, tmp_path, family):
    train = make_raw(
        raw_row(datetime(2016, 1, 4, 8), temp=270.0),
        raw_row(datetime(2016, 1, 9, 9), temp=280.0, main="Rain"),
        raw_row(datetime(2016, 2, 5, 23), temp=290.0),
    )
    # Température manquante et libellé météo inconnu du train.
    new = make_raw(raw_row(datetime(2017, 12, 31, 5), temp=None, main="Tornado"))
    model = preprocessing_pipeline(family).fit(train)
    model.write().overwrite().save(str(tmp_path / family))
    inputs = new.select(*INPUT_COLUMNS)
    row = PipelineModel.load(str(tmp_path / family)).transform(inputs).first()
    assert row["temp_imputed"] == 280.0  # médiane du train
    assert row["features"] == model.transform(inputs).first()["features"]
    assert row["features"].size == len(model.transform(train).first()["features"])


def test_pipeline_rejects_unknown_family():
    with pytest.raises(ValueError):
        preprocessing_pipeline("autre")
