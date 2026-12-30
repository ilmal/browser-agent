"""The display stack binds x11vnc to loopback only.

Found live 2026-12-30 (SEC-R2-BROWSERDESK-02): x11vnc listened on all
interfaces with -nopw, so a pod reaching the pod IP on :5900 skipped the
noVNC/nginx Origin gate and took over the desktop. websockify already
connects to localhost:5900, so loopback is all x11vnc needs.
"""

from types import SimpleNamespace

from browser_agent import __main__ as entry


class _FakeProc:
    def __init__(self, argv):
        self.argv = argv

    def terminate(self):
        pass


def _capture(monkeypatch):
    calls = []
    monkeypatch.setattr(entry.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(entry.time, "sleep", lambda _s: None)
    monkeypatch.setattr(entry.os.path, "exists", lambda _p: False)
    monkeypatch.setattr(
        entry.subprocess, "Popen", lambda argv: calls.append(argv) or _FakeProc(argv)
    )
    monkeypatch.setenv("MANAGE_DISPLAY", "true")
    monkeypatch.setenv("DISPLAY", ":97")
    settings = SimpleNamespace(screen_width=1280, screen_height=800, screen_depth=24, novnc_port=6080)
    entry._start_display(settings)
    return calls


def test_x11vnc_listens_on_loopback_only(monkeypatch):
    calls = _capture(monkeypatch)
    x11vnc = next(c for c in calls if c[0] == "x11vnc")
    i = x11vnc.index("-listen")
    assert x11vnc[i + 1] == "127.0.0.1"
    assert x11vnc[x11vnc.index("-rfbport") + 1] == "5900"


def test_websockify_still_targets_localhost_5900(monkeypatch):
    calls = _capture(monkeypatch)
    ws = next(c for c in calls if c[0] == "websockify")
    assert ws[-1] == "localhost:5900"
