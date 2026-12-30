"""Computer-use bench, stress and diagnostics.

The bench's whole point is a comparable number, so the tests pin the things
that make it comparable: the fixture corpus must match the upstream one in
scripts/ (no drift), the summary arithmetic, persistence under DATA_ROOT/bench,
and that an unconfigured VLM arm says so instead of pretending to score.
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

REPO = Path(__file__).resolve().parents[1]


def test_fixtures_match_the_upstream_bench():
    """bench_fixtures must not drift from scripts/laya_pick_bench.FIXTURES."""
    from browser_agent.bench_fixtures import FIXTURES as shipped

    src = (REPO / "scripts" / "laya_pick_bench.py").read_text()
    names = re.findall(r'Fixture\(\s*\n?\s*"([a-z0-9-]+)"', src)
    assert [f.name for f in shipped] == names
    goals = re.findall(r'Fixture\(\s*\n?\s*"[a-z0-9-]+",\s*\n?\s*"([^"]+)"', src)
    assert [f.goal for f in shipped] == goals
    assert len(shipped) == 18


def test_summary_arithmetic():
    from browser_agent.bench import summary_of

    rows = [
        {"arm": "dom", "hit": True, "seconds": 1.0},
        {"arm": "dom", "hit": False, "seconds": 3.0},
        {"arm": "vlm", "hit": True, "seconds": 2.0},
    ]
    s = summary_of(rows, ["dom", "vlm"])
    assert s["dom"] == {"hit": 1, "total": 2, "accuracy": 0.5, "avg_s": 2.0}
    assert s["vlm"]["accuracy"] == 1.0


def test_stress_payloads_are_bounded_and_labelled():
    from browser_agent.bench import stress_payloads

    assert len(stress_payloads(3, url="https://example.com", task="t")) == 3
    assert len(stress_payloads(500, url="", task="t")) == 50
    p = stress_payloads(2, url="https://example.com", task="read it")[0]
    assert p["stress"] == "burst-1/2" and p["url"] == "https://example.com"


class _Page:
    """A tiny page: records the html and returns a canned dom candidate set."""

    def __init__(self):
        self.html = ""

    async def set_content(self, html):
        self.html = html

    async def wait_for_load_state(self):
        pass


@pytest.fixture
def bot_env(tmp_path: Path, monkeypatch):
    """A bot's own app, temp roots, stubbed browser (same shape as test_roster)."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PROFILES_ROOT", str(tmp_path / "profiles"))
    monkeypatch.setenv("CONTROL_TOKEN", "test-token")

    import importlib

    from browser_agent import api, config

    importlib.reload(config)
    importlib.reload(api)
    return api


@pytest.fixture
def hub_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("REGISTRY_PATH", str(tmp_path / "bots.json"))
    monkeypatch.setenv("PROFILES_ROOT", str(tmp_path / "profiles"))
    monkeypatch.setenv("CONTROL_TOKEN", "test-token")
    monkeypatch.setenv("HUB_TOKEN", "test-token")
    monkeypatch.setenv("BOT_PROBE_TIMEOUT_S", "0.2")
    monkeypatch.setenv("RECIPES_DIR", str(tmp_path / "recipes"))

    import importlib

    from browser_agent import config, hub

    # Not recipe_store: reloading it rebinds RecipeStore, and test_recipe_store's
    # module-level "from ... import RecipeStore" would then hold the old class
    # while the reloaded functions isinstance-check the new one.
    importlib.reload(config)
    importlib.reload(hub)
    return hub


@pytest.fixture
def settings(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PROFILES_ROOT", str(tmp_path / "profiles"))
    monkeypatch.setenv("CONTROL_TOKEN", "test-token")

    import importlib

    from browser_agent import config

    importlib.reload(config)
    return config.load_settings()


def test_run_bench_scores_against_known_targets(settings, monkeypatch):
    from browser_agent import bench
    from browser_agent.bench_fixtures import FIXTURES

    async def fake_arm(page, fx, st):
        return fx.name in ("nav-pricing", "order-submit"), 0.25, "picked"

    monkeypatch.setitem(bench.ARMS, "dom", fake_arm)
    page = _Page()
    res = asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
        bench.run_bench(settings, page_factory=lambda: page, arms=["dom"], fixtures=FIXTURES[:4])
    )
    assert len(res.rows) == 4
    assert res.summary["dom"]["hit"] == 2
    stored = bench.get_result(settings, res.id)
    assert stored is not None and stored["summary"]["dom"]["total"] == 4
    assert bench.list_results(settings)[0]["id"] == res.id


def test_a_missing_vlm_url_is_reported_not_scored():
    from browser_agent.bench import _arm_vlm
    from browser_agent.bench_fixtures import FIXTURES

    class S:
        cu_vlm_url = ""
        cu_vlm_model = ""

    ok, secs, msg = asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
        _arm_vlm(_Page(), FIXTURES[0], S())
    )
    assert ok is False and "not configured" in msg


def test_get_result_refuses_path_shaped_ids(settings):
    from browser_agent.bench import get_result

    assert get_result(settings, "../../etc/passwd") is None
    assert get_result(settings, "abcdef123456") is None


def test_diag_and_stress_endpoints(bot_env, monkeypatch):
    from fastapi.testclient import TestClient

    api = bot_env
    H = {"Authorization": "Bearer test-token"}

    class _FakePage:
        url = "data:text/html,idle"

    class _FakeSession:
        account = "default"
        is_running = staticmethod(lambda: True)

        def set_account(self, name):
            pass

        async def stop(self):
            pass

        async def start(self):
            pass

        async def page(self):
            return _FakePage()

    class _FakeLLM:
        healthy = staticmethod(lambda: asyncio.sleep(0, result=True))

        @staticmethod
        async def healthy():
            return True

    class _Ctx:
        async def new_page(self):
            raise RuntimeError("no probe tab in tests")

    async def _start():
        return _Ctx()

    fake = _FakeSession()
    api.session = fake
    fake.start = _start  # type: ignore[method-assign]
    api.runner.session = fake
    api.runner.llm = _FakeLLM()

    with TestClient(api.app) as c:
        d = c.get("/api/diag", headers=H)
        assert d.status_code == 200
        body = d.json()
        assert body["browser_running"] is True
        assert body["llm_reachable"] is True
        assert "recordings_free_bytes" in body

        st = c.post("/api/stress", headers=H, json={"n": 2, "url": "https://example.com", "task": "read the heading"})
        assert st.status_code == 200
        assert st.json()["queued"] == 2

        bad = c.post("/api/stress", headers=H, json={"n": 1, "task": "  "})
        assert bad.status_code == 400

        bench = c.get("/api/bench", headers=H)
        assert bench.status_code == 200
        assert bench.json()["baselines"]["dom"]["accuracy"] == 1.0
        assert bench.json()["vlm_configured"] is False


def test_roster_has_the_new_computer_use_tabs_and_no_farms_tab(bot_env):
    roster = REPO / "src" / "browser_agent" / "ui" / "roster.html"
    html = roster.read_text()
    assert 'data-tab="cu"' in html and 'data-tab="recordings"' in html
    assert 'data-tab="farms"' not in html
    assert 'id="view-cu"' in html and 'id="view-recordings"' in html
    assert "function refreshDiag" in html and "function refreshRecordings" in html
    assert "function refreshBench" in html and "function queueStress" in html


def test_hub_aggregates_diag_and_proxies_bench(hub_env, monkeypatch):
    from fastapi.testclient import TestClient

    reg = hub_env.registry.Registry()
    hub_env.registry.upsert(reg, "linkedin", name="LinkedIn", job="x")
    hub_env.registry.save(hub_env.settings.registry_path, reg)

    calls = []

    class _Resp:
        status_code = 200
        text = ""

        def json(self_inner):
            return {"reachable": True, "screenshot_ms": 42, "browser_running": True}

    async def fake_get(self, url, headers=None):
        calls.append(("GET", url))
        return _Resp()

    async def fake_post(self, url, json=None, headers=None):
        calls.append(("POST", url, json))
        return _Resp()

    import httpx

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    with TestClient(hub_env.app) as c:
        H = {"Authorization": "Bearer test-token"}
        d = c.get("/api/diag", headers=H)
        assert d.status_code == 200
        bots = d.json()["bots"]
        assert bots[0]["profile"] == "linkedin" and bots[0]["screenshot_ms"] == 42
        b = c.post("/api/bots/linkedin/bench", headers=H, json={"arms": ["dom"]})
        assert b.status_code == 200
        assert any(u[1].endswith("/api/bench") for u in calls)
        assert c.post("/api/bots/nope/bench", headers=H, json={}).status_code == 404
