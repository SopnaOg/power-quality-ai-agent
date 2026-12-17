"""Shared test setup: make the project importable and make sure no API key leaks in."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """Every test runs as if there were no API key, so pytest never calls the real API."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture(scope="session")
def models():
    """(bundle, results): loaded from models/ or trained once if missing."""
    from pq.model import load_or_train
    return load_or_train()


@pytest.fixture(scope="session")
def bundle(models):
    return models[0]
