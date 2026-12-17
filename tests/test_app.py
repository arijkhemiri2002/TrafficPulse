"""Tests de l'interface : chaque page s'exécute sans erreur avec les résultats enregistrés."""

import pytest
from streamlit.testing.v1 import AppTest

from src.utils.config import PROJECT_ROOT, get_path

VIEWS = PROJECT_ROOT / "app" / "views"

pytestmark = pytest.mark.skipif(
    not (get_path("models") / "congestion" / "metadata.json").is_file(),
    reason="modèles absents : python main.py train puis train-congestion",
)


def open_view(name: str) -> AppTest:
    page = AppTest.from_file(str(VIEWS / f"{name}.py"), default_timeout=120).run()
    assert not page.exception
    assert not page.error
    return page


@pytest.mark.parametrize("name", ["overview", "eda", "models"])
def test_static_pages_render(name):
    assert open_view(name).title


def test_prediction_page_returns_volume_and_level(spark):
    page = open_view("prediction")
    assert not page.metric
    page.button[0].click().run()
    assert not page.exception
    assert page.metric[0].label == "Volume prédit"
    assert page.metric[0].value.endswith("véh./h")


def test_streaming_page_opens_without_starting_the_stream(spark):
    page = open_view("streaming")
    assert page.button[0].label == "Démarrer"
    assert not page.button[0].disabled


def test_missing_results_show_instructions(monkeypatch, tmp_path):
    monkeypatch.setattr("src.visualization.run.get_path", lambda key: tmp_path)
    page = AppTest.from_file(str(VIEWS / "overview.py")).run()
    assert not page.exception
    assert "main.py preprocess" in page.error[0].value
