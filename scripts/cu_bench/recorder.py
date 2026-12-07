"""Record a computer-use run: frames to an mp4, decisions to a JSONL sidecar.

Layout per run (under the recordings root):

    <root>/runs/<run_id>/frames/000001.jpg ...
    <root>/runs/<run_id>/steps.jsonl
    <root>/runs/<run_id>/run.mp4
    <root>/runs/<run_id>/manifest.json

The step log is the review substrate: each row says which frame was on screen
when a decision was made, what was decided, by whom (agent or the operator),
and whether the gateway allowed it. A reviewer replays ``run.mp4`` and jumps to
``frame`` to see the exact pixels the decision was made against.

Frames are captured from the page itself (Playwright screenshot), not the
display server: on cn1 Chromium's screenshot path hangs under load and a
screencast would require a display that the pod does not have.

Usage as a library:

    rec = Recorder(root, run_id="a-1f2e")
    await rec.start(page)
    rec.step(action="click", target="Submit order", point=(x, y), verdict="allow")
    await rec.stop(outcome="done")
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import re
import shutil
import subprocess
import time

RUN_ID_OK = re.compile(r"^[a-z0-9][a-z0-9.-]{0,63}$")


class Recorder:
    """Frame capture + step log + mp4, for one run."""

    def __init__(self, root: pathlib.Path, run_id: str, *, fps: float = 4.0) -> None:
        if not RUN_ID_OK.match(run_id):
            raise ValueError(f"run id must be a short slug, got {run_id!r}")
        self.dir = pathlib.Path(root) / "runs" / run_id
        self.frames = self.dir / "frames"
        self.frames.mkdir(parents=True, exist_ok=True)
        self._interval = 1.0 / fps
        self._page = None
        self._task: asyncio.Task | None = None
        self._seq = 0
        self._frame = 0
        self._started = time.time()
        self._steps = []

    # -- lifecycle ----------------------------------------------------------

    async def start(self, page) -> None:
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

    async def stop(self, *, outcome: str = "", note: str = "") -> dict:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        (self.dir / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in self._steps))
        mp4 = self.dir / "run.mp4"
        frames = len(list(self.frames.glob("*.jpg")))
        encoded = False
        if frames:
            actual_fps = max(1.0, frames / max(1e-3, time.time() - self._started))
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{actual_fps:.2f}",
                 "-i", str(self.frames / "%06d.jpg"),
                 # x264 refuses odd dimensions; a phone viewport is 412x915.
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(mp4)],
                capture_output=True, text=True,
            )
            encoded = r.returncode == 0 and mp4.exists()
        manifest = {
            "run_id": self.dir.name,
            "outcome": outcome,
            "note": note,
            "duration_s": round(time.time() - self._started, 2),
            "frames": frames,
            "steps": len(self._steps),
            "video": encoded,
            "video_bytes": mp4.stat().st_size if encoded else 0,
            "encoded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
        return manifest


def prune(root: pathlib.Path, keep_days: int = 30) -> list[str]:
    """Delete runs older than ``keep_days``; returns the run ids removed."""
    cutoff = time.time() - keep_days * 86400
    runs = pathlib.Path(root) / "runs"
    removed = []
    for d in sorted(runs.iterdir()) if runs.exists() else []:
        if d.is_dir() and d.stat().st_mtime < cutoff:
            shutil.rmtree(d)
            removed.append(d.name)
    return removed
