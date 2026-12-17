"""Chargement de la configuration centrale et résolution des chemins."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Lit config.yaml une seule fois par processus."""
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Configuration introuvable : {CONFIG_PATH}")
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def get_path(key: str) -> Path:
    """Retourne le chemin absolu d'une entrée de la section `paths`."""
    paths = load_config()["paths"]
    if key not in paths:
        raise KeyError(f"Chemin inconnu '{key}'. Valeurs possibles : {sorted(paths)}")
    return PROJECT_ROOT / paths[key]
