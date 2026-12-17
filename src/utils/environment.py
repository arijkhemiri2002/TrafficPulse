"""Préparation de l'environnement d'exécution de Spark (Java, Hadoop, Python).

Les variables ne sont modifiées que pour le processus courant : la
configuration du système n'est jamais touchée.
"""

import os
import re
import sys
from pathlib import Path

import pyspark

# Versions de Java prises en charge par Spark 4.0.
SUPPORTED_JAVA = (17, 21)
IS_WINDOWS = os.name == "nt"


class EnvironmentSetupError(RuntimeError):
    """Un prérequis local de Spark est absent ou incompatible."""


def java_major_version(java_home: Path) -> int | None:
    """Lit la version majeure d'un JDK, ou None si le dossier n'est pas un JDK valide."""
    executable = java_home / "bin" / ("java.exe" if IS_WINDOWS else "java")
    release = java_home / "release"
    if not executable.is_file() or not release.is_file():
        return None
    content = release.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r'JAVA_VERSION="(\d+)', content)
    return int(match.group(1)) if match else None


def _java_candidates() -> list[Path]:
    """Liste les JDK possibles, JAVA_HOME étant prioritaire."""
    candidates = []
    if os.environ.get("JAVA_HOME"):
        candidates.append(Path(os.environ["JAVA_HOME"]))
    roots = [Path.home() / ".jdks"]
    if IS_WINDOWS:
        program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        roots += [program_files / name for name in ("Eclipse Adoptium", "Java", "Microsoft")]
    else:
        roots.append(Path("/usr/lib/jvm"))
    for root in roots:
        if root.is_dir():
            candidates += sorted(path for path in root.iterdir() if path.is_dir())
    return candidates


def find_java_home() -> Path:
    """Retourne le premier JDK compatible avec Spark."""
    for candidate in _java_candidates():
        if java_major_version(candidate) in SUPPORTED_JAVA:
            return candidate
    raise EnvironmentSetupError(
        f"Aucun JDK compatible trouvé (versions acceptées : {SUPPORTED_JAVA}). "
        "Installez un JDK 17 ou 21 et renseignez JAVA_HOME."
    )


def find_hadoop_home() -> Path | None:
    """Localise winutils.exe et hadoop.dll, indispensables sous Windows uniquement."""
    if not IS_WINDOWS:
        return None
    hadoop_home = Path(os.environ.get("HADOOP_HOME", r"C:\hadoop"))
    missing = [
        name for name in ("winutils.exe", "hadoop.dll") if not (hadoop_home / "bin" / name).is_file()
    ]
    if missing:
        raise EnvironmentSetupError(
            f"Fichiers absents de {hadoop_home / 'bin'} : {', '.join(missing)}. "
            "Ils sont requis par Spark pour écrire des fichiers sous Windows."
        )
    return hadoop_home


def prepare_environment() -> dict[str, str]:
    """Configure le processus courant pour Spark et retourne les valeurs retenues."""
    java_home = find_java_home()
    hadoop_home = find_hadoop_home()
    # Une installation globale de Spark (SPARK_HOME) d'une autre version
    # chargerait des JAR incompatibles : on impose ceux du paquet pyspark installé.
    spark_home = Path(pyspark.__file__).resolve().parent

    values = {
        "JAVA_HOME": str(java_home),
        "SPARK_HOME": str(spark_home),
        "PYSPARK_PYTHON": sys.executable,
        "PYSPARK_DRIVER_PYTHON": sys.executable,
        "SPARK_LOCAL_IP": "127.0.0.1",
    }
    binaries = [str(java_home / "bin")]
    if hadoop_home is not None:
        values["HADOOP_HOME"] = str(hadoop_home)
        binaries.append(str(hadoop_home / "bin"))
    os.environ.update(values)

    current = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join(binaries + [p for p in current if p not in binaries])
    return values
