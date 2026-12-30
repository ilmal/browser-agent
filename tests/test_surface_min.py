"""The unauthenticated surface is liveness only.

SEC-R2-BROWSERDESK-05: /docs, /redoc and /openapi.json enumerated every route
without a bearer, and /healthz returned profile/account/llm state. Nginx only
proxies the locations it names, so the docs pages were reachable only
directly — but the schema itself and the health body were open on both the
hub and a bot.
"""

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def apps(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("REGISTRY_PATH", str(tmp_path / "bots.json"))
    monkeypatch.setenv("PROFILES_ROOT", str(tmp_path / "profiles"))
    monkeypatch.setenv("CONTROL_TOKEN", "control-token")
    monkeypatch.setenv("HUB_TOKEN", "hub-token")
    monkeypatch.setenv("RECIPES_DIR", str(tmp_path / "recipes"))
    monkeypatch.setenv("BOT_PROBE_TIMEOUT_S", "0.1")
    from browser_agent import api, config, hub

    importlib.reload(config)
    importlib.reload(api)
    importlib.reload(hub)
    hub.farm_runner._interval = 3600.0
    return api, hub


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_docs_routes_are_gone_on_hub_and_bot(apps, path):
    api, hub = apps
    with TestClient(hub.app) as c:
        assert c.get(path).status_code == 404
    with TestClient(api.app) as c:
        assert c.get(path).status_code == 404


def test_healthz_is_liveness_only_on_hub_and_bot(apps):
    api, hub = apps
    with TestClient(hub.app) as c:
        body = c.get("/healthz").json()
        assert body == {"ok": True}
    with TestClient(api.app) as c:
        body = c.get("/healthz").json()
        assert body == {"ok": True}
