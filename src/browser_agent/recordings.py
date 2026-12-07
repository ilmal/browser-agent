"""Per-task recordings: frames to an mp4, decisions to a JSONL sidecar.

Every task can be replayed later — the review view reads ``run.mp4`` and jumps
to the frame a decision was made against. The step log is the review substrate:
each row says which frame was on screen, what was decided, and by whom (the
agent or the operator steering).

Frames come from the page itself (Playwright screenshot), not the display
server, so a recording works wherever the browser works. Recording is
best-effort everywhere: a failed screenshot or a missing ffmpeg degrades to a
shorter log, never to a failed task. The ``prune`` loop keeps the recordings
volume bounded; a space guard skips recording entirely when the volume is
nearly full rather than letting frames fill the disk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

RUN_ID_OK = re.compile(r"^[a-z0-9][a-z0-9.-]{0,63}$")
#: Recording stops (and new runs refuse to start) below this much free space.
MIN_FREE_BYTES = 1 << 30
#: Activity kinds that become step rows. A navigate is not a decision; a
#: gate verdict, an agent step and an error are.
STEP_KINDS = frozenset({"step", "agent", "gate", "error"})

_FFMPEG = shutil.which("ffmpeg")


def free_bytes(path: Path) -> int:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return 0


@dataclass
class Recorder:
    """Frame capture + step log + mp4, for one task run."""

    root: Path
    run_id: str
    fps: float = 2.0
    dir: Path = field(init=False)
    frames: Path = field(init=False)
    _page: Any = None
    _task: asyncio.Task | None = field(default=None, repr=False)
    _interval: float = field(init=False, repr=False)
    _frame: int = 0
    _seq: int = 0
    _started: float = field(init=False, repr=False)
    _steps: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _seen_activity: int = 0

    def __post_init__(self) -> None:
        if not RUN_ID_OK.match(self.run_id):
            raise ValueError(f"run id must be a short slug, got {self.run_id!r}")
        self.dir = self.root / self.run_id
        self.frames = self.dir / "frames"
        self.frames.mkdir(parents=True, exist_ok=True)
        self._interval = 1.0 / max(0.5, min(self.fps, 2.0))
        self._started = time.time()

    # -- capture ------------------------------------------------------------

    async def start(self, page: Any) -> None:
        self._page = page
        self._task = asyncio.create_task(self._capture())

    async def _capture(self) -> None:
        while True:
            t0 = time.time()
            try:
                await self._page.screenshot(
                    path=str(self.frames / f"{self._frame:06d}.jpg"), type="jpeg", quality=85, timeout=5000
                )
                self._frame += 1
            except Exception:
                pass  # a missed frame must never end the run
            await asyncio.sleep(max(0.0, self._interval - (time.time() - t0)))

    # -- steps --------------------------------------------------------------

    def step(self, *, action: str, target: str = "", point=None, verdict: str = "", actor: str = "agent", note: str = "") -> None:
        self._seq += 1
        self._steps.append(
            {
                "seq": self._seq,
                "at": round(time.time() - self._started, 3),
                "frame": self._frame,
                "actor": actor,
                "action": action,
                "target": target[:120],
                "point": [round(point[0], 1), round(point[1], 1)] if point else None,
                "verdict": verdict,
                "note": note[:200],
            }
        )

    def sync_activity(self, activity: Any) -> None:
        """Fold new activity entries into step rows.

        The runner's activity feed is where every layer already reports (plan
        steps, agent steps, gate verdicts); polling it keeps the recorder from
        being wired into each of them. An entry carrying ``human: True`` was
        typed by the operator.
        """
        try:
            entries = activity.entries
        except Exception:
            return
        while self._seen_activity < len(entries):
            e = entries[self._seen_activity]
            self._seen_activity += 1
            kind = e.get("kind", "")
            if kind in STEP_KINDS or e.get("human"):
                self.step(
                    action=e.get("human") and "steer" or kind,
                    target=e.get("text", ""),
                    actor="human" if e.get("human") else "agent",
                    note=e.get("kind", ""),
                )

    # -- lifecycle ----------------------------------------------------------

    async def stop(self, *, outcome: str = "", note: str = "") -> dict:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        (self.dir / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in self._steps))
        mp4 = self.dir / "run.mp4"
        encoded = False
        n = self._frame
        if n and _FFMPEG:
            actual_fps = max(1.0, n / max(1e-3, time.time() - self._started))
            r = await asyncio.to_thread(
                subprocess.run,
                [_FFMPEG, "-y", "-loglevel", "error", "-framerate", f"{actual_fps:.2f}",
                 "-i", str(self.frames / "%06d.jpg"),
                 # x264 refuses odd dimensions; a phone viewport is 412x915.
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(mp4)],
                capture_output=True, text=True,
            )
            encoded = r.returncode == 0 and mp4.exists()
            if not encoded:
                # A failed encode leaves a broken file behind; the endpoint
                # would serve it as a playable video, so it goes.
                mp4.unlink(missing_ok=True)
                log.warning("recording %s: ffmpeg failed rc=%s", self.run_id, r.returncode)
        manifest = {
            "run_id": self.run_id,
            "outcome": outcome,
            "note": note,
            "duration_s": round(time.time() - self._started, 2),
            "frames": n,
            "steps": len(self._steps),
            "video": encoded,
            "video_bytes": mp4.stat().st_size if encoded else 0,
            "encoded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
        return manifest


def prune(root: Path, keep_days: int = 30) -> list[str]:
    """Delete run dirs older than ``keep_days``; returns the run ids removed."""
    cutoff = time.time() - keep_days * 86400
    removed = []
    for d in sorted(Path(root).iterdir()) if Path(root).exists() else []:
        if d.is_dir() and d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    return removed


def start_recording(settings, activity: Any, run_id: str, page_get) -> Recorder | None:
    """Begin a recording if enabled and the volume can take it; else None."""
    if not settings.recordings_enabled:
        return None
    if free_bytes(settings.recordings_root) < MIN_FREE_BYTES:
        log.warning("recordings volume nearly full — run %s not recorded", run_id)
        return None
    try:
        rec = Recorder(settings.recordings_root, run_id, fps=settings.recordings_fps)
    except Exception:
        log.warning("recording %s could not start", run_id, exc_info=True)
        return None

    async def capture() -> None:
        try:
            page = await page_get()
            await rec.start(page)
        except Exception:
            log.warning("recording %s: no page to capture", run_id, exc_info=True)

    async def follow() -> None:
        while True:
            rec.sync_activity(activity)
            await asyncio.sleep(1.0)

    rec._bg = asyncio.create_task(capture())  # noqa: SLF001  (module-internal handle)
    rec._follow = asyncio.create_task(follow())  # noqa: SLF001
    return rec


async def stop_recording(rec: Recorder | None, outcome: str) -> None:
    if rec is None:
        return
    for name in ("_bg", "_follow"):
        t = getattr(rec, name, None)
        if t:
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass
            except Exception:
                log.debug("recording %s: %s task ended with error", rec.run_id, name, exc_info=True)
            setattr(rec, name, None)
    try:
        await rec.stop(outcome=outcome)
    except Exception:
        log.warning("recording %s could not finish", rec.run_id, exc_info=True)
