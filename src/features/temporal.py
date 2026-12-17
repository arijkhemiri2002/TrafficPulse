"""Caractéristiques temporelles calculées à partir de `date_time`."""

from pyspark.ml.feature import SQLTransformer

from src.features.holidays import holiday_calendar


def temporal_transformer() -> SQLTransformer:
    """Étape Spark ML ajoutant les caractéristiques temporelles.

    SQLTransformer est natif : il est sauvegardé avec le pipeline et s'applique
    à l'identique à l'entraînement, en prédiction unitaire et en streaming.
    """
    holidays = ", ".join(f"DATE'{day.isoformat()}'" for day in holiday_calendar())
    return SQLTransformer(
        statement=f"""
        SELECT *,
               hour + 24 * greatest(is_weekend, is_holiday) AS hour_profile
        FROM (
            SELECT *,
                   hour(date_time)                              AS hour,
                   day(date_time)                               AS day,
                   month(date_time)                             AS month,
                   year(date_time)                              AS year,
                   weekday(date_time) + 1                       AS day_of_week,
                   int(weekday(date_time) >= 5)                 AS is_weekend,
                   int(to_date(date_time) IN ({holidays}))      AS is_holiday,
                   CASE WHEN month(date_time) IN (12, 1, 2) THEN 'Hiver'
                        WHEN month(date_time) IN (3, 4, 5)  THEN 'Printemps'
                        WHEN month(date_time) IN (6, 7, 8)  THEN 'Été'
                        ELSE 'Automne' END                      AS season
            FROM __THIS__
        )
        """
    )
