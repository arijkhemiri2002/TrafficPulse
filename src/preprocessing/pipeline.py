"""Étapes Spark ML de preprocessing, partagées par tous les modèles.

Les étapes ajustables (médianes, catégories) apprennent uniquement sur les
données passées à `fit`, c'est-à-dire le train.

`rain_1h` et `snow_1h` ne sont pas utilisées : elles valent toujours 0 certaines
années alors que la météo indique pluie ou neige. `weather_main` porte cette
information de façon plus fiable.
"""

from typing import Literal

from pyspark.ml import Estimator, Pipeline, Transformer
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler

from src.features.temporal import temporal_transformer

ModelFamily = Literal["linear", "tree"]

TARGET = "traffic_volume"
FEATURES = "features"
# Colonnes à fournir pour obtenir une prédiction.
INPUT_COLUMNS = ("date_time", "temp", "clouds_all", "weather_main")

WEATHER_NUMERIC = ["temp", "clouds_all"]
IMPUTED = [f"{name}_imputed" for name in WEATHER_NUMERIC]


def preprocessing_stages(family: ModelFamily) -> list[Estimator | Transformer]:
    """Construit les étapes adaptées à une famille de modèles.

    - linear : heure, jour et mois encodés en one-hot, car leur effet n'est pas
      linéaire. `hour_profile` (48 modalités) distingue en plus les heures des
      jours ouvrés de celles des week-ends et jours fériés.
    - tree : valeurs entières brutes, que les arbres découpent et combinent seuls.
    """
    if family == "linear":
        calendar_onehot = ["hour_profile", "day_of_week", "month"]
        calendar_numeric: list[str] = []
    elif family == "tree":
        calendar_onehot = []
        calendar_numeric = ["hour", "day_of_week", "month", "day", "is_weekend", "is_holiday"]
    else:
        raise ValueError(f"Famille de modèles inconnue : {family}")

    to_encode = ["weather_index", *calendar_onehot]
    encoded = [f"{name}_vec" for name in to_encode]
    return [
        temporal_transformer(),
        Imputer(strategy="median", inputCols=WEATHER_NUMERIC, outputCols=IMPUTED),
        # keep : un libellé météo jamais vu à l'entraînement ne provoque pas d'erreur.
        StringIndexer(inputCol="weather_main", outputCol="weather_index", handleInvalid="keep"),
        OneHotEncoder(inputCols=to_encode, outputCols=encoded, handleInvalid="keep"),
        VectorAssembler(inputCols=[*calendar_numeric, *IMPUTED, *encoded], outputCol=FEATURES),
    ]


def preprocessing_pipeline(family: ModelFamily) -> Pipeline:
    return Pipeline(stages=preprocessing_stages(family))
