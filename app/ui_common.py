"""Éléments partagés par les pages de l'interface."""

import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.congestion.training import load_thresholds
from src.models.registry import ModelNotFoundError, load_model
from src.models.training import REGRESSION_MODEL
from src.utils.config import get_path
from src.utils.environment import EnvironmentSetupError
from src.utils.logging_config import get_logger
from src.utils.spark_session import get_spark
from src.visualization.run import load_table

logger = get_logger("app")

LEVEL_BADGES = {
    "Faible": ("green", ":material/check_circle:"),
    "Modérée": ("orange", ":material/error:"),
    "Élevée": ("red", ":material/warning:"),
}


def number(value: float) -> str:
    """Formate un entier avec une espace entre les milliers."""
    return f"{value:,.0f}".replace(",", "\u202f")


def decimal(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def level_badge(level: str) -> None:
    color, icon = LEVEL_BADGES[level]
    st.badge(f"Congestion {level.lower()}", color=color, icon=icon)


def table(name: str) -> pd.DataFrame:
    """Lit un tableau de résultats, ou arrête la page avec une consigne claire."""
    try:
        return load_table(name)
    except FileNotFoundError:
        st.error(
            "Résultats absents. Exécutez d'abord, dans l'ordre : "
            "`python main.py preprocess`, `eda`, `train`, puis `train-congestion`."
        )
        st.stop()


def figure(name: str, caption: str) -> None:
    """Affiche une figure enregistrée dans reports/figures."""
    path = get_path("figures") / f"{name}.png"
    if path.is_file():
        st.image(str(path))
        st.caption(caption)
    else:
        st.warning(f"Figure absente : {path.name}")


@st.cache_resource(show_spinner="Démarrage de Spark et chargement du modèle…")
def _load_resources():
    """Session Spark, modèle et seuils : chargés une seule fois, jamais réentraînés."""
    spark = get_spark("TrafficPulse-interface")
    return spark, load_model(REGRESSION_MODEL), load_thresholds()


def resources():
    try:
        return _load_resources()
    except (ModelNotFoundError, EnvironmentSetupError) as error:
        st.error(str(error))
        st.stop()


class StreamJob:
    """Exécute la démonstration du flux en arrière-plan, une seule à la fois."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, spark, days: int) -> None:
        with self._lock:
            if self.running:
                return
            self.error = None
            self._thread = threading.Thread(target=self._run, args=(spark, days), daemon=True)
            self._thread.start()

    def _run(self, spark, days: int) -> None:
        from src.streaming.run import run_stream

        try:
            run_stream(spark, days=days)
        except Exception as error:  # affichée dans la page, détaillée dans les logs
            logger.exception("Échec de la démonstration du flux")
            self.error = str(error).splitlines()[0]


@st.cache_resource
def stream_job() -> StreamJob:
    return StreamJob()
