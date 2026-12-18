"""The computer-use perception bench, in the pod.

Runs the 18-fixture corpus (``bench_fixtures.FIXTURES``) against the live
browser session and scores each arm against the fixture's known target:

- ``dom`` — DOM candidate lines (``extract_candidates``) -> the configured
  picker (``picker.ElementPicker``): the production path for web pages.
  Baseline measured in the spike: 18/18 at ~2.8 s.
- ``vlm`` — the raw screenshot -> an OpenAI-compatible vision endpoint
  (``CU_VLM_URL``, e.g. the llama-server running Qwen3.5-4B on cn1). Only
  offered when the URL is set: it is an external dependency, not something the
  pod runs. Baseline: 13/18 at ~1.35 s.

OCR-as-text was measured in the spike (12/18 at ~23 s) and is deliberately not
an arm here: it lost on both accuracy and speed and would add a 100 MB+
dependency to the image.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from .bench_fixtures import FIXTURES, Fixture
from .config import Settings
from .picker import ElementPicker
from .recipes._candidates import PICKER_CAP, extract_candidates
from .recipes._plan_exec import state_text as page_state_text

log = logging.getLogger(__name__)

#: The fixed choice list the VLM arm shows alongside the screenshot (kept
#: identical to the spike's so the 13/18 baseline is comparable).
_VLM_ELEMENTS = (
    "Element: accept all cookies (accept)\n"
    "Element: reject all cookies (reject)\n"
    "Element: open cookie settings (settings)\n"
    "Element: close the dialog (close)\n"
    "Element: save (save)\n"
    "Element: cancel (cancel)\n"
    "Element: submit the order (submit)\n"
    "Element: next page (next)\n"
    "Element: previous page (prev)\n"
    "Element: go to the pricing page (pricing)\n"
    "Element: go to the about page (about)\n"
    "Element: go home (home)\n"
    "Element: contact us (contact)\n"
    "Element: sign up (signup)\n"
    "Element: log in (login)\n"
    "Element: open settings (settings)\n"
    "Element: buy (buy)\n"
    "Element: download report (download)\n"
    "Element: choose the team plan (team)\n"
    "Element: open the changelog (changelog)\n"
    "Element: email field (email)\n"
    "Element: password field (password)\n"
    "Element: search field (search)\n"
    "Element: comment field (comment)"
)


def _hit(fx: Fixture, picked: str) -> bool:
    low = picked.lower()
    return any(m.lower() in low for m in fx.expect_any)


def _fixture_id(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")


async def _arm_dom(page, fx: Fixture, settings: Settings) -> tuple[bool, float, str]:
    picker = ElementPicker(dataclasses.replace(settings, picker_enabled=True))
    t = time.time()
    cands = await extract_candidates(page, fx.base, PICKER_CAP, mode=fx.mode)
    lines = cands.lines
    picked = ""
    ok = False
    if lines:
        idx, _conf = await picker.pick(fx.goal, await page_state_text(page, 400), lines, op=fx.mode)
        if idx is not None and 0 <= idx < len(lines):
            picked = lines[idx]
            ok = _hit(fx, picked)
    return ok, time.time() - t, picked[:80]


async def _arm_vlm(page, fx: Fixture, settings: Settings) -> tuple[bool, float, str]:
    if not settings.cu_vlm_url:
        return False, 0.0, "vlm arm not configured (CU_VLM_URL unset)"
    t = time.time()
    shot = await page.screenshot(type="jpeg", quality=80)
    prompt = (
        f"Goal: {fx.goal}\nElements:\n{_VLM_ELEMENTS}\n"
        "Which one element accomplishes the goal on this screen? "
        "Answer with exactly: Element: <name> (<id>)"
    )
    body = {
        "temperature": 0,
        "max_tokens": 64,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(shot).decode()}},
            ],
        }],
    }
    if settings.cu_vlm_model:
        body["model"] = settings.cu_vlm_model
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        r = await client.post(settings.cu_vlm_url, json=body)
        r.raise_for_status()
        raw = r.json()["choices"][0]["message"].get("content") or ""
    return _hit(fx, raw), time.time() - t, raw.strip()[:80]


ARMS = {"dom": _arm_dom, "vlm": _arm_vlm}


@dataclasses.dataclass
class BenchResult:
    id: str
    started_at: float
    finished_at: float
    arms: list[str]
    rows: list[dict[str, Any]]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "arms": self.arms,
            "rows": self.rows,
            "summary": self.summary,
        }


def summary_of(rows: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in arms:
        arm_rows = [r for r in rows if r["arm"] == arm]
        n = len(arm_rows)
        hit = sum(1 for r in arm_rows if r["hit"])
        avg = sum(r["seconds"] for r in arm_rows) / n if n else 0.0
        out[arm] = {"hit": hit, "total": n, "accuracy": round(hit / n, 3) if n else 0.0, "avg_s": round(avg, 2)}
    return out


async def run_bench(
    settings: Settings,
    *,
    page_factory,
    arms: list[str] | None = None,
    fixtures: list[Fixture] | None = None,
) -> BenchResult:
    """Run the corpus. ``page_factory`` returns an open Playwright page.

    One bench at a time is the caller's responsibility (api.py guards it with
    a lock) — two benches on one browser would interleave on the same pages.
    """
    chosen = [a for a in (arms or ["dom", "vlm"]) if a in ARMS]
    if not chosen:
        chosen = ["dom"]
    started = time.time()
    rows: list[dict[str, Any]] = []
    page = page_factory()
    if asyncio.iscoroutine(page):
        page = await page
    try:
        for fx in fixtures if fixtures is not None else FIXTURES:
            for arm in chosen:
                try:
                    await page.set_content(fx.html)
                    await page.wait_for_load_state()
                    ok, secs, picked = await ARMS[arm](page, fx, settings)
                except Exception as exc:  # one broken fixture must not stop the sweep
                    ok, secs, picked = False, 0.0, f"ERROR {type(exc).__name__}: {exc}"
                rows.append({
                    "fixture": fx.name,
                    "arm": arm,
                    "hit": ok,
                    "seconds": round(secs, 3),
                    "picked": picked,
                })
    finally:
        with_close = getattr(page, "close", None)
        if with_close is not None:
            try:
                await with_close()
            except Exception:
                pass
    res = BenchResult(id=uuid.uuid4().hex[:12], started_at=started, finished_at=time.time(),
                      arms=chosen, rows=rows, summary=summary_of(rows, chosen))
    _store(settings, res)
    return res


def bench_dir(settings: Settings) -> Path:
    return settings.data_root / "bench"


def _store(settings: Settings, res: BenchResult) -> None:
    try:
        d = bench_dir(settings)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{res.id}.json").write_text(json.dumps(res.to_dict(), indent=1))
    except Exception:
        log.warning("bench result %s could not be saved", res.id, exc_info=True)


def list_results(settings: Settings, limit: int = 50) -> list[dict[str, Any]]:
    d = bench_dir(settings)
    out = []
    if d.is_dir():
        files = sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[: max(1, min(limit, 200))]:
            try:
                out.append(json.loads(p.read_text()))
            except Exception:
                continue
    return out


def get_result(settings: Settings, bench_id: str) -> dict[str, Any] | None:
    if not re.fullmatch(r"[0-9a-f]{12}", bench_id):
        return None
    p = bench_dir(settings) / f"{bench_id}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


#: Measured baselines from the spike (scripts/cu_bench), shown beside live runs.
BASELINES = {
    "dom": {"accuracy": 1.0, "avg_s": 2.81, "note": "18/18, cn1 spike 2026-12-07"},
    "vlm": {"accuracy": 0.72, "avg_s": 1.35, "note": "Qwen3.5-4B, 13/18, cn1 spike 2026-12-07"},
    "ocr": {"accuracy": 0.67, "avg_s": 23.0, "note": "RapidOCR, 12/18, not an in-pod arm"},
}


# -- stress -------------------------------------------------------------------


def stress_payloads(n: int, *, url: str, task: str) -> list[dict[str, Any]]:
    """The n payloads for a stress burst — identical asks, distinct labels.

    The runner is serial per bot, so a burst is a queue-depth test: it measures
    how long each attempt takes and whether any fail under repetition.
    """
    n = max(1, min(int(n), 50))
    base = {"url": url, "task": task} if url else {"task": task}
    return [{**base, "stress": f"burst-{i + 1}/{n}"} for i in range(n)]


# -- diagnostics --------------------------------------------------------------


async def screenshot_probe(page) -> int:
    """Milliseconds for one screenshot, or -1 if capture is broken."""
    t = time.time()
    try:
        await page.screenshot(type="jpeg", quality=60, timeout=8000)
        return int((time.time() - t) * 1000)
    except Exception:
        return -1
