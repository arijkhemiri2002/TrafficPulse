"""Configuration des logs : console et fichier rotatif."""

import logging
from logging.handlers import RotatingFileHandler

from src.utils.config import get_path, load_config

ROOT_LOGGER = "trafficpulse"


def get_logger(name: str) -> logging.Logger:
    """Retourne un logger du projet, en installant les handlers au premier appel."""
    root = logging.getLogger(ROOT_LOGGER)
    if not root.handlers:
        settings = load_config()["logging"]
        log_dir = get_path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        handlers = (
            logging.StreamHandler(),
            RotatingFileHandler(
                log_dir / settings["file"], maxBytes=1_000_000, backupCount=2, encoding="utf-8"
            ),
        )
        for handler in handlers:
            handler.setFormatter(formatter)
            root.addHandler(handler)
        root.setLevel(settings["level"])
        root.propagate = False
    return root.getChild(name)
