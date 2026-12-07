"""The recordings module and its endpoints.

Recording is a review aid, so its failure modes matter more than its features:
a broken recorder must never fail a task, a missing ffmpeg must degrade to
frames+steps only, and the endpoints must refuse path-shaped ids rather than
serve arbitrary directories.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from browser_agent.recordings import Recorder, free_bytes, prune, start_recording  # noqa: E402


class _FramePage:
    """A page whose screenshots are tiny jpegs (one pixel, hand-made)."""

    url = "data:text/html,idle"

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.shots = 0

    async def screenshot(self, *, path: str, type: str, quality: int, timeout: int):  # noqa: A002
        if self.fail:
            raise RuntimeError("screenshot boom")
        self.shots += 1
        # Bytes, not pixels: nothing in these tests decodes them. ffmpeg is
        # absent in unit tests and the endpoints only check existence.
        Path(path).write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 64)


class _Activity:
    def __init__(self):
        self.entries = []


def _done(rec: Recorder) -> None:
    for name in ("_task", "_bg", "_follow"):
        t = getattr(rec, name, None)
        if t:
            t.cancel()


def test_frames_and_steps_land(tmp_path: Path):
    page = _FramePage()
    rec = Recorder(tmp_path, "run-abc", fps=2)
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(_frames(rec, page))
    rows = [json.loads(l) for l in (rec.dir / "steps.jsonl").read_text().splitlines()]
    assert rows and rows[0]["frame"] >= 1
    assert (rec.dir / "manifest.json").exists()


async def _frames(rec: Recorder, page: _FramePage):
    await rec.start(page)
    await asyncio.sleep(0.65)  # one interval at the capped 2 fps
    rec.step(action="click", target="Sign in", point=(10.0, 20.0), verdict="allow")
    await asyncio.sleep(0.2)
    await rec.stop(outcome="done")


def test_step_track_survives_missing_ffmpeg(tmp_path: Path, monkeypatch):
    import browser_agent.recordings as mods

    monkeypatch.setattr(mods, "_FFMPEG", None)
    rec = Recorder(tmp_path, "run-xyz", fps=2)
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(_frames(rec, _FramePage()))
    manifest = json.loads((rec.dir / "manifest.json").read_text())
    assert manifest["video"] is False
    assert manifest["steps"] == 1  # the decision record is the point, not the mp4


def test_screenshot_failure_never_stops_the_run(tmp_path: Path):
    rec = Recorder(tmp_path, "run-bad", fps=2)
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(_frames(rec, _FramePage(fail=True)))
    manifest = json.loads((rec.dir / "manifest.json").read_text())
    assert manifest["frames"] == 0
    assert manifest["steps"] == 1  # steps survive with nothing captured


def test_sync_activity_maps_human_and_kinds(tmp_path: Path):
    rec = Recorder(tmp_path, "run-act", fps=2)
    act = _Activity()
    act.entries = [
        {"kind": "step", "text": "navigate example.com"},
        {"kind": "gate", "text": "laya confirm 0.94"},
        {"kind": "info", "text": "steer: go back", "human": True},
        {"kind": "info", "text": "background noise"},
    ]
    rec.sync_activity(act)
    rec.sync_activity(act)  # second pass must not re-log
    assert [s["actor"] for s in rec._steps] == ["agent", "agent", "human"]
    assert rec._steps[-1]["action"] == "steer"
    _done(rec)


def test_prune_removes_only_old(tmp_path: Path):
    import os
    old = tmp_path / "old-run"
    new = tmp_path / "new-run"
    old.mkdir()
    new.mkdir()
    os.utime(old, (0, 0))
    assert prune(tmp_path, keep_days=30) == ["old-run"]
    assert new.exists() and not old.exists()


def test_start_recording_skips_when_full(tmp_path: Path, monkeypatch):
    import browser_agent.recordings as mods

    settings = type("S", (), {})()
    settings.recordings_enabled = True
    settings.recordings_root = tmp_path
    settings.recordings_fps = 2.0
    monkeypatch.setattr(mods, "free_bytes", lambda _p: 0)
    assert start_recording(settings, _Activity(), "run-full", None) is None
    monkeypatch.setattr(mods, "free_bytes", lambda _p: mods.MIN_FREE_BYTES * 10)
    settings.recordings_enabled = False
    assert start_recording(settings, _Activity(), "run-off", None) is None


def test_free_bytes_on_missing_dir(tmp_path: Path):
    assert free_bytes(tmp_path / "nope") == 0


# -- endpoints ---------------------------------------------------------------


@pytest.fixture
def bot(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PROFILES_ROOT", str(tmp_path / "profiles"))
    monkeypatch.setenv("CONTROL_TOKEN", "test-token")
    monkeypatch.setenv("RECORDINGS_ENABLED", "true")
    monkeypatch.setenv("RECORDINGS_ROOT", str(tmp_path / "recordings"))

    import importlib

    from browser_agent import api, config

    importlib.reload(config)
    importlib.reload(api)

    class _Session:
        account = "default"

        def set_account(self, name):
            self.account = name

        async def stop(self):
            pass

        async def start(self):
            pass

        async def page(self):
            return _FramePage()

        def is_running(self):
            return True

    stub = _Session()
    api.session = stub
    api.runner.session = stub
    return api


def _client(api):
    from fastapi.testclient import TestClient

    return TestClient(api.app)


H = {"Authorization": "Bearer test-token"}


def test_recording_endpoints_roundtrip(bot, tmp_path: Path):
    rec = Recorder(tmp_path / "recordings", "run-e2e", fps=2)
    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(_frames(rec, _FramePage()))
    with _client(bot) as c:
        listed = c.get("/api/recordings", headers=H).json()
        assert listed["enabled"] is True
        assert listed["recordings"][0]["run_id"] == "run-e2e"
        assert c.get("/api/recordings/run-e2e", headers=H).json()["outcome"] == "done"
        assert c.get("/api/recordings/run-e2e/steps", headers=H).json()["steps"][0]["action"] == "click"
        manifest = c.get("/api/recordings/run-e2e", headers=H).json()
        video = c.get("/api/recordings/run-e2e/video", headers=H)
        # ffmpeg presence decides the video, not the recording: both states
        # are legal, and the manifest is the authority on which this is.
        assert video.status_code == (200 if manifest["video"] else 404)
        if manifest["video"]:
            assert video.headers["content-type"].startswith("video/mp4")
        assert c.get("/api/recordings/run-e2e/frames/000000.jpg", headers=H).status_code == 200
        assert c.delete("/api/recordings/run-e2e", headers=H).json() == {"deleted": "run-e2e"}
        assert c.get("/api/recordings/run-e2e", headers=H).status_code == 404


def test_recording_endpoints_refuse_path_ids(bot):
    # Directly against the guard: an HTTP client normalises ".", ".." and
    # slashes before the server sees them, which would test the client.
    from browser_agent import api
    from fastapi import HTTPException

    # Settings is frozen by design; the test pokes around it the same way the
    # module would not.
    object.__setattr__(api.settings, "recordings_root", Path("/tmp/does-not-exist-recordings"))
    for rid in ("..%2F..%2Fetc", "a/b", ".", "..", "x/"):
        with pytest.raises(HTTPException) as ei:
            api._recording_dir(rid)
        assert ei.value.status_code == 404
