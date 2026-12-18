"""The /api/call adapter the agents platform drives.

It is the one synchronous entry point: one instruction in, one terminal status
plus the recording manifest out, bounded by wait_secs. The tests pin the
contract the gateway depends on: a completed task returns its result, an empty
task is refused, and a task that does not finish inside the window comes back
as ``timeout`` with the run id rather than hanging the caller.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def bot_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PROFILES_ROOT", str(tmp_path / "profiles"))
    monkeypatch.setenv("CONTROL_TOKEN", "test-token")
    monkeypatch.setenv("RECORDINGS_ROOT", str(tmp_path / "recordings"))

    import importlib

    from browser_agent import api, config

    importlib.reload(config)
    importlib.reload(api)
    return api


H = {"Authorization": "Bearer test-token"}


def _client(api):
    from fastapi.testclient import TestClient

    return TestClient(api.app)


def test_call_returns_terminal_result(bot_env, monkeypatch):
    api = bot_env
    from browser_agent.tasks import Task, TaskStatus

    def fake_submit(recipe, payload, **kw):
        task = Task(recipe=recipe, payload=payload)
        task.status = TaskStatus.DONE
        task.result = {"answer": "Example Domain"}
        task.detail = "plan succeeded"
        runner = api.runner
        runner.tasks[task.id] = task
        return task

    monkeypatch.setattr(api.runner, "submit", fake_submit)
    with _client(api) as c:
        res = c.post("/api/call", headers=H, json={"task": "read the heading", "url": "https://example.com"})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "done"
        assert body["result"] == {"answer": "Example Domain"}
        assert body["run_id"]
        assert body["recordings"] is None  # no manifest was written for this fake run


def test_call_times_out_without_hanging(bot_env, monkeypatch):
    api = bot_env
    from browser_agent.tasks import Task, TaskStatus

    def fake_submit(recipe, payload, **kw):
        task = Task(recipe=recipe, payload=payload)
        task.status = TaskStatus.RUNNING
        api.runner.tasks[task.id] = task
        return task

    monkeypatch.setattr(api.runner, "submit", fake_submit)
    with _client(api) as c:
        res = c.post("/api/call", headers=H, json={"task": "wait forever", "wait_secs": 1})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "timeout"
        assert body["run_id"]


def test_call_refuses_empty_task(bot_env):
    api = bot_env
    with _client(api) as c:
        res = c.post("/api/call", headers=H, json={"task": "   "})
        assert res.status_code == 400


def test_call_includes_the_recording_manifest_when_present(bot_env, monkeypatch, tmp_path: Path):
    api = bot_env
    from browser_agent.tasks import Task, TaskStatus

    def fake_submit(recipe, payload, **kw):
        task = Task(recipe=recipe, payload=payload)
        task.status = TaskStatus.DONE
        task.result = {}
        d = api.settings.recordings_root / task.id
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text('{"run_id":"x","video":true,"video_bytes":10}')
        api.runner.tasks[task.id] = task
        return task

    monkeypatch.setattr(api.runner, "submit", fake_submit)
    with _client(api) as c:
        body = c.post("/api/call", headers=H, json={"task": "x"}).json()
        assert body["recordings"] == {"run_id": "x", "video": True, "video_bytes": 10}
