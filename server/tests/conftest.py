import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The mock backend needs no weights, torch or GPU, so the whole HTTP surface is testable
# anywhere. Set before importing anything that reads Settings.
os.environ.setdefault("AIRLLM_BACKEND", "mock")
os.environ.setdefault("AIRLLM_MODEL", "mock-model")


@pytest.fixture
def make_client():
    """Build a TestClient over an app with per-test settings overrides."""
    import dataclasses

    from fastapi.testclient import TestClient

    from airllm_server.config import load_settings
    from airllm_server.main import create_app

    clients = []

    def factory(**overrides) -> "TestClient":
        settings = dataclasses.replace(load_settings(), **overrides)
        client = TestClient(create_app(settings))
        client.__enter__()  # runs the lifespan, which builds the engine
        clients.append(client)
        return client

    yield factory

    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()
