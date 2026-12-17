"""Téléchargement du dataset officiel UCI et contrôle de son intégrité."""

import gzip
import hashlib
import io
import os
import zipfile
import zlib
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from src.utils.config import get_path, load_config
from src.utils.logging_config import get_logger

logger = get_logger("data.download")

TIMEOUT_SECONDS = 60


class DatasetError(RuntimeError):
    """Le dataset est absent, corrompu ou non conforme."""


def sha256_of(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def dataset_path() -> Path:
    """Chemin local du CSV brut."""
    return get_path("raw_data") / load_config()["dataset"]["filename"]


def is_valid(path: Path, expected_sha256: str) -> bool:
    """Indique si le fichier existe et correspond à l'empreinte attendue."""
    return path.is_file() and sha256_of(path.read_bytes()) == expected_sha256


def extract_csv(archive: bytes, filename: str) -> bytes:
    """Extrait le CSV de l'archive UCI (ZIP contenant un fichier gzip)."""
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            return gzip.decompress(bundle.read(f"{filename}.gz"))
    except (zipfile.BadZipFile, KeyError, OSError, EOFError, zlib.error) as error:
        raise DatasetError(f"Archive illisible ou contenu inattendu : {error}") from error


def download_dataset(force: bool = False) -> Path:
    """Télécharge le CSV si nécessaire et retourne son chemin.

    Le fichier n'est écrit qu'après vérification de son empreinte : un
    téléchargement interrompu ne laisse jamais de données partielles.
    """
    settings = load_config()["dataset"]
    target = dataset_path()
    if not force and is_valid(target, settings["sha256"]):
        logger.info("Dataset déjà présent et intègre : %s", target)
        return target

    logger.info("Téléchargement depuis %s", settings["url"])
    try:
        with urlopen(settings["url"], timeout=TIMEOUT_SECONDS) as response:
            archive = response.read()
    except (URLError, OSError) as error:
        raise DatasetError(
            f"Téléchargement impossible ({error}). Vous pouvez placer le CSV officiel "
            f"manuellement ici : {target}"
        ) from error

    content = extract_csv(archive, settings["filename"])
    digest = sha256_of(content)
    if digest != settings["sha256"]:
        raise DatasetError(
            f"Empreinte SHA-256 inattendue : {digest} au lieu de {settings['sha256']}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, target)
    logger.info("Dataset enregistré et vérifié : %s (%d octets)", target, len(content))
    return target
