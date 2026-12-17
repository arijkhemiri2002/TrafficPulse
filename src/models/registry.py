"""Sauvegarde et rechargement du modèle sélectionné et de ses métadonnées."""

import json
from pathlib import Path
from typing import Any

from pyspark.ml import PipelineModel

from src.utils.config import get_path


class ModelNotFoundError(RuntimeError):
    """Aucun modèle entraîné n'est disponible."""


def model_dir(name: str) -> Path:
    return get_path("models") / name


def save_model(model: PipelineModel, name: str, metadata: dict[str, Any]) -> Path:
    """Enregistre le pipeline complet (preprocessing compris) et ses métadonnées."""
    model.write().overwrite().save(str(model_dir(name) / "pipeline"))
    return save_metadata(name, metadata)


def save_metadata(name: str, metadata: dict[str, Any]) -> Path:
    target = model_dir(name)
    target.mkdir(parents=True, exist_ok=True)
    content = json.dumps(metadata, indent=2, ensure_ascii=False)
    (target / "metadata.json").write_text(content, encoding="utf-8")
    return target


def load_metadata(name: str) -> dict[str, Any]:
    path = model_dir(name) / "metadata.json"
    if not path.is_file():
        raise ModelNotFoundError(
            f"'{name}' absent. Lancez : python main.py train, puis train-congestion"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(name: str) -> PipelineModel:
    """Recharge le pipeline. Une session Spark doit être active."""
    load_metadata(name)
    return PipelineModel.load(str(model_dir(name) / "pipeline"))
