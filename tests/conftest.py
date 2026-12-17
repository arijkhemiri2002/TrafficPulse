"""Fixtures partagées par les tests."""

import pytest

from src.utils.spark_session import get_spark


@pytest.fixture(scope="session")
def spark():
    """Session Spark unique pour toute la suite de tests."""
    session = get_spark("TrafficPulse-tests")
    yield session
    session.stop()
