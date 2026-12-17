"""Point d'entrée en ligne de commande du projet TrafficPulse."""

import argparse
import sys
from datetime import datetime

from src.data.download import DatasetError, download_dataset
from src.models.predict import InvalidSituationError
from src.models.registry import ModelNotFoundError
from src.utils.config import load_config
from src.utils.environment import EnvironmentSetupError
from src.utils.logging_config import get_logger

logger = get_logger("main")


def command_check_env(_: argparse.Namespace) -> int:
    from src.utils.diagnostics import run_diagnostics

    return 0 if run_diagnostics() else 1


def command_download(args: argparse.Namespace) -> int:
    download_dataset(force=args.force)
    return 0


def command_inspect(_: argparse.Namespace) -> int:
    from src.data.loader import load_raw, validate
    from src.utils.spark_session import get_spark

    download_dataset()
    spark = get_spark()
    try:
        df = load_raw(spark)
        validate(df, load_config()["dataset"]["expected_rows"])
        df.printSchema()
        df.show(5, truncate=False)
    finally:
        spark.stop()
    return 0


def command_preprocess(_: argparse.Namespace) -> int:
    from src.preprocessing.run import run_preprocessing
    from src.utils.spark_session import get_spark

    spark = get_spark()
    try:
        run_preprocessing(spark)
    finally:
        spark.stop()
    return 0


def command_eda(_: argparse.Namespace) -> int:
    from src.utils.spark_session import get_spark
    from src.visualization.run import run_eda

    spark = get_spark()
    try:
        run_eda(spark)
    finally:
        spark.stop()
    return 0


def command_train(_: argparse.Namespace) -> int:
    from src.models.training import run_training
    from src.utils.spark_session import get_spark
    from src.visualization.run import run_model_figures

    spark = get_spark()
    try:
        run_training(spark)
        run_model_figures()
    finally:
        spark.stop()
    return 0


def command_train_congestion(_: argparse.Namespace) -> int:
    from src.congestion.training import run_congestion
    from src.utils.spark_session import get_spark
    from src.visualization.run import run_congestion_figures

    spark = get_spark()
    try:
        run_congestion(spark)
        run_congestion_figures()
    finally:
        spark.stop()
    return 0


def command_predict(args: argparse.Namespace) -> int:
    from src.congestion.training import load_thresholds
    from src.models.predict import predict_one
    from src.models.registry import load_model
    from src.models.training import REGRESSION_MODEL
    from src.utils.spark_session import get_spark

    spark = get_spark()
    try:
        model, thresholds = load_model(REGRESSION_MODEL), load_thresholds()
        volume = predict_one(spark, model, args.date, args.temp, args.clouds, args.weather)
        logger.info(
            "%s -> volume prédit : %.0f véhicules/h, congestion : %s",
            args.date, volume, thresholds.label_of(volume),
        )
    finally:
        spark.stop()
    return 0


def command_stream(args: argparse.Namespace) -> int:
    from src.streaming.run import run_stream
    from src.utils.spark_session import get_spark

    spark = get_spark()
    try:
        predictions, statistics = run_stream(spark, args.days, args.interval)
        predictions.filter("niveau_observe = 'Élevée'").show(10, truncate=False)
        statistics.show(12, truncate=False)
    finally:
        spark.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TrafficPulse : prédiction du trafic urbain")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-env", help="vérifier Python, Java, Hadoop et Spark")
    check.set_defaults(handler=command_check_env)

    download = commands.add_parser("download", help="télécharger et vérifier le dataset UCI")
    download.add_argument("--force", action="store_true", help="retélécharger même si présent")
    download.set_defaults(handler=command_download)

    inspect = commands.add_parser("inspect", help="charger le dataset et contrôler sa conformité")
    inspect.set_defaults(handler=command_inspect)

    preprocess = commands.add_parser("preprocess", help="nettoyer les données et les enregistrer")
    preprocess.set_defaults(handler=command_preprocess)

    eda = commands.add_parser("eda", help="produire les tableaux et figures de l'analyse")
    eda.set_defaults(handler=command_eda)

    train = commands.add_parser("train", help="entraîner, comparer et enregistrer les modèles")
    train.set_defaults(handler=command_train)

    congestion = commands.add_parser("train-congestion", help="définir et évaluer la congestion")
    congestion.set_defaults(handler=command_train_congestion)

    predict = commands.add_parser("predict", help="prédire le volume et la congestion")
    predict.add_argument("--date", type=datetime.fromisoformat, required=True,
                         help="date et heure locales, ex. 2018-07-10T17:00")
    predict.add_argument("--temp", type=float, default=10.0, help="température en °C")
    predict.add_argument("--clouds", type=float, default=40.0, help="couverture nuageuse en %%")
    predict.add_argument("--weather", default="Clouds", help="météo, ex. Clear, Rain, Snow")
    predict.set_defaults(handler=command_predict)

    stream = commands.add_parser("stream", help="simuler et traiter un flux d'observations")
    stream.add_argument("--days", type=int, help="nombre de jours simulés")
    stream.add_argument("--interval", type=float, help="secondes entre deux fichiers")
    stream.set_defaults(handler=command_stream)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.handler(args)
    except (EnvironmentSetupError, DatasetError, ModelNotFoundError, InvalidSituationError) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
