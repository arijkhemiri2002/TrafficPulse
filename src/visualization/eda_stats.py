"""Agrégations PySpark de l'analyse exploratoire.

Chaque fonction retourne un petit DataFrame Spark déjà agrégé : Pandas
n'intervient qu'ensuite, pour l'affichage.
"""

from datetime import date

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, StringType, StructType

from src.features.holidays import holiday_calendar
from src.utils.spark_session import local_dataframe

VOLUME = "traffic_volume"
HOLIDAY_SCHEMA = StructType().add("jour", DateType()).add("evenement", StringType())
WET_WEATHER = ("Rain", "Drizzle", "Thunderstorm")


def data_quality(raw: DataFrame) -> DataFrame:
    """Anomalies du fichier brut."""
    span = F.timestamp_diff("HOUR", F.min("date_time"), F.max("date_time")) + 1
    unique_hours = F.countDistinct("date_time")
    return raw.agg(
        F.count("*").alias("lignes"),
        unique_hours.alias("heures_uniques"),
        (F.count("*") - F.countDistinct(*raw.columns)).alias("doublons_stricts"),
        (span - unique_hours).alias("heures_absentes"),
        F.count_if(F.col("temp") <= 0).alias("temperatures_0K"),
        F.count_if(F.col("rain_1h") > 300).alias("pluies_aberrantes"),
        F.count_if(F.col(VOLUME) == 0).alias("volumes_nuls"),
    )


def volume_distribution(df: DataFrame, width: int = 250) -> DataFrame:
    """Effectif par classe de volume."""
    bucket = (F.floor(F.col(VOLUME) / width) * width).alias("classe")
    return df.groupBy(bucket).agg(F.count("*").alias("heures")).orderBy("classe")


def volume_summary(df: DataFrame) -> DataFrame:
    quantiles = {"q25": 0.25, "mediane": 0.5, "q75": 0.75}
    return df.agg(
        F.avg(VOLUME).alias("moyenne"),
        F.stddev(VOLUME).alias("ecart_type"),
        F.min(VOLUME).alias("minimum"),
        *(F.percentile(VOLUME, F.lit(q)).alias(name) for name, q in quantiles.items()),
        F.max(VOLUME).alias("maximum"),
    )


def hourly_profile(df: DataFrame) -> DataFrame:
    """Volume moyen par heure, jours ouvrés contre week-ends et jours fériés."""
    day_off = F.greatest("is_weekend", "is_holiday").alias("jour_non_ouvre")
    return df.groupBy(day_off, "hour").agg(F.avg(VOLUME).alias("volume")).orderBy("jour_non_ouvre", "hour")


def hour_by_weekday(df: DataFrame) -> DataFrame:
    return (
        df.filter("is_holiday = 0")
        .groupBy("day_of_week", "hour")
        .agg(F.avg(VOLUME).alias("volume"))
        .orderBy("day_of_week", "hour")
    )


def peak_hours(df: DataFrame) -> DataFrame:
    """Heures de pointe : heures des jours ouvrés dont la moyenne dépasse le 3e quartile global."""
    threshold = df.agg(F.percentile(VOLUME, F.lit(0.75))).first()[0]
    return hourly_profile(df).filter((F.col("jour_non_ouvre") == 0) & (F.col("volume") >= threshold))


def monthly_series(df: DataFrame) -> DataFrame:
    """Volume moyen et couverture (part des heures présentes) de chaque mois."""
    month = F.date_format("date_time", "yyyy-MM").alias("mois")
    hours_in_month = F.day(F.last_day(F.to_date(F.min("date_time")))) * 24
    return (
        df.groupBy(month)
        .agg(F.avg(VOLUME).alias("volume"), (F.count("*") / hours_in_month).alias("couverture"))
        .orderBy("mois")
    )


def daily_average_by(df: DataFrame, column: str) -> DataFrame:
    """Volume moyen par modalité, en donnant le même poids à chaque heure de la journée.

    Les heures absentes ne sont pas réparties uniformément ; une moyenne simple
    refléterait donc aussi les heures disponibles.
    """
    return (
        df.groupBy(column, "hour")
        .agg(F.avg(VOLUME).alias("v"))
        .groupBy(column)
        .agg(F.avg("v").alias("volume"))
        .orderBy(column)
    )


def with_expected_volume(df: DataFrame) -> DataFrame:
    """Ajoute le volume habituel du même jour de semaine à la même heure (hors fériés)."""
    usual = (
        df.filter("is_holiday = 0")
        .groupBy("day_of_week", "hour")
        .agg(F.avg(VOLUME).alias("attendu"))
    )
    return df.join(F.broadcast(usual), ["day_of_week", "hour"])


def deviation_by(df: DataFrame, column: str, min_hours: int = 100) -> DataFrame:
    """Écart brut et écart à créneau horaire égal, en %, pour chaque modalité.

    La météo dépend de l'heure (brume la nuit, nuages le jour) : l'écart brut
    mélange donc l'effet de la météo et celui de l'heure.
    """
    mean = df.agg(F.avg(VOLUME)).first()[0]
    return (
        with_expected_volume(df)
        .groupBy(column)
        .agg(
            F.count("*").alias("heures"),
            (100 * (F.avg(VOLUME) / mean - 1)).alias("ecart_brut"),
            (100 * (F.sum(VOLUME) / F.sum("attendu") - 1)).alias("ecart_ajuste"),
        )
        .filter(F.col("heures") >= min_hours)
        .orderBy("ecart_ajuste")
    )


def temperature_effect(df: DataFrame) -> DataFrame:
    """Écart ajusté par tranche de 5 °C."""
    celsius = F.col("temp") - 273.15
    binned = df.filter("temp IS NOT NULL").withColumn("tranche", (F.floor(celsius / 5) * 5).cast("int"))
    return deviation_by(binned, "tranche").orderBy("tranche")


def holiday_effect(spark: SparkSession, df: DataFrame, raw: DataFrame) -> DataFrame:
    """Écart ajusté de chaque jour férié et du premier jour de la State Fair."""
    days: dict[date, str] = holiday_calendar(2012, 2018)
    fairs = raw.filter("holiday = 'State Fair'").select(F.to_date("date_time")).collect()
    days |= {row[0]: "State Fair (non férié)" for row in fairs}
    names = local_dataframe(spark, list(days.items()), HOLIDAY_SCHEMA)
    tagged = df.withColumn("jour", F.to_date("date_time")).join(F.broadcast(names), "jour")
    usual = with_expected_volume(df).select("date_time", "attendu")
    return (
        tagged.join(usual, "date_time")
        .groupBy("evenement")
        .agg(
            F.countDistinct("jour").alias("jours"),
            (100 * (F.sum(VOLUME) / F.sum("attendu") - 1)).alias("ecart_ajuste"),
        )
        .orderBy("ecart_ajuste")
    )


def sensor_reliability(df: DataFrame) -> DataFrame:
    """Part des heures pluvieuses ou neigeuses ayant une quantité mesurée non nulle."""
    wet = F.col("weather_main").isin(*WET_WEATHER)
    snow = F.col("weather_main") == "Snow"
    return (
        df.groupBy("year")
        .agg(
            F.count_if(wet).alias("heures_pluie"),
            (100 * F.count_if(wet & (F.col("rain_1h") > 0)) / F.count_if(wet)).alias("pct_pluie_mesuree"),
            F.count_if(snow).alias("heures_neige"),
            (100 * F.count_if(snow & (F.col("snow_1h") > 0)) / F.count_if(snow)).alias("pct_neige_mesuree"),
        )
        .orderBy("year")
    )


def correlations(df: DataFrame) -> DataFrame:
    """Corrélation linéaire de Pearson de chaque variable numérique avec le volume."""
    names = ["hour", "temp", "clouds_all", "rain_1h", "snow_1h", "month", "day_of_week"]
    wide = df.agg(*(F.corr(name, "traffic_volume").alias(name) for name in names))
    return wide.unpivot([], names, "variable", "correlation").orderBy(F.abs("correlation").desc())


def lowest_days(df: DataFrame, limit: int = 8) -> DataFrame:
    """Journées quasi complètes les plus basses par rapport à l'habitude."""
    return (
        with_expected_volume(df)
        .groupBy(F.to_date("date_time").alias("jour"))
        .agg(
            F.count("*").alias("heures"),
            F.avg(VOLUME).alias("volume"),
            (100 * (F.sum(VOLUME) / F.sum("attendu") - 1)).alias("ecart_ajuste"),
        )
        .filter("heures >= 20")
        .orderBy("ecart_ajuste")
        .limit(limit)
    )
