"""Tests de la configuration et de l'environnement local."""

import os
import sys
from pathlib import Path

import pyspark
import pytest

from src.utils import environment
from src.utils.config import PROJECT_ROOT, get_path
from src.utils.diagnostics import CHECKS


def make_jdk(root: Path, version: str) -> Path:
    (root / "bin").mkdir(parents=True)
    (root / "bin" / ("java.exe" if os.name == "nt" else "java")).touch()
    (root / "release").write_text(f'JAVA_VERSION="{version}"\n', encoding="utf-8")
    return root


def test_get_path_is_absolute_and_rejects_unknown_key():
    assert get_path("raw_data") == PROJECT_ROOT / "data" / "raw"
    with pytest.raises(KeyError):
        get_path("inexistant")


def test_java_major_version(tmp_path):
    assert environment.java_major_version(make_jdk(tmp_path / "jdk", "21.0.10")) == 21
    assert environment.java_major_version(tmp_path / "absent") is None


def test_invalid_java_home_falls_back_to_compatible_jdk(tmp_path, monkeypatch):
    make_jdk(tmp_path / ".jdks" / "jdk-11", "11.0.2")
    expected = make_jdk(tmp_path / ".jdks" / "jdk-17", "17.0.1")
    monkeypatch.setenv("JAVA_HOME", str(tmp_path / "supprime"))
    monkeypatch.setattr(environment.Path, "home", lambda: tmp_path)
    assert environment.find_java_home() == expected


def test_missing_java_raises_clear_error(monkeypatch):
    monkeypatch.setattr(environment, "_java_candidates", lambda: [])
    with pytest.raises(environment.EnvironmentSetupError, match="JDK"):
        environment.find_java_home()


def test_spark_uses_project_installation(spark):
    assert spark.version == pyspark.__version__
    assert Path(os.environ["SPARK_HOME"]) == Path(pyspark.__file__).resolve().parent
    assert os.environ["PYSPARK_PYTHON"] == sys.executable
    assert spark.conf.get("spark.sql.session.timeZone") == "UTC"


@pytest.mark.parametrize("name", CHECKS)
def test_spark_capability(spark, tmp_path, name):
    CHECKS[name](spark, tmp_path)
