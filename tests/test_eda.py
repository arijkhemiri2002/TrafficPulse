"""Tests des agrégations de l'analyse exploratoire."""

from datetime import datetime

import pytest
from pyspark.sql.types import IntegerType, StringType, StructType, TimestampNTZType

from src.features.temporal import temporal_transformer
from src.utils.spark_session import local_dataframe
from src.visualization import eda_stats
from src.visualization.style import signed_percent

SCHEMA = (
    StructType()
    .add("date_time", TimestampNTZType())
    .add("weather_main", StringType())
    .add("traffic_volume", IntegerType())
)


@pytest.fixture
def observations(spark):
    rows = []
    for day in (5, 12, 19, 26):  # quatre lundis non fériés de juin 2017
        snowy = day == 26
        rows.append((datetime(2017, 6, day, 8), "Snow" if snowy else "Clear", 4000 if snowy else 6000))
        rows.append((datetime(2017, 6, day, 2), "Clear", 300))
    return temporal_transformer().transform(local_dataframe(spark, rows, SCHEMA))


def test_adjusted_deviation_removes_hour_effect(observations):
    rows = {
        row["weather_main"]: row
        for row in eda_stats.deviation_by(observations, "weather_main", min_hours=1).collect()
    }
    # La neige n'est observée qu'à 8 h : écart brut positif, mais négatif à heure égale.
    assert rows["Snow"]["ecart_brut"] > 0
    assert rows["Snow"]["ecart_ajuste"] == pytest.approx(100 * (4000 / 5500 - 1))


def test_monthly_coverage(observations):
    row = eda_stats.monthly_series(observations).first()
    assert row["mois"] == "2017-06"
    assert row["couverture"] == pytest.approx(8 / 720)


def test_daily_average_gives_equal_weight_to_hours(spark):
    rows = [(datetime(2017, 6, 5, 8), "Clear", 6000)] * 3 + [(datetime(2017, 6, 5, 2), "Clear", 300)]
    df = temporal_transformer().transform(local_dataframe(spark, rows, SCHEMA))
    assert eda_stats.daily_average_by(df, "month").first()["volume"] == pytest.approx(3150)


def test_signed_percent_has_no_negative_zero():
    assert signed_percent(-0.3) == "0 %"
    assert signed_percent(2.6) == "+3 %"
