"""Build the computer-use perception corpus from the pick bench's own fixtures.

Every recorded sample carries what the perception arms need to be compared on
the same footing:

- ``screenshot.png`` — what a pixel model sees (phone viewport, device scale 2,
  so boxes are 2x CSS pixels).
- ``dom.json`` — the DOM candidate lines (``_candidates.extract_candidates``)
  with each line's exact bounding box: the structured arm's input.
- ``targets.json`` — the ground-truth target boxes (the fixture's expected
  labels), which is what every arm is scored against.

The fixture list is imported from ``laya_pick_bench.FIXTURES`` so this corpus
cannot drift from the bench the picker was chosen on.

Usage: ``python scripts/cu_bench/build_corpus.py [out_dir]``

Runs on Firefox: on cn1 every Chromium build (Playwright's and the Puppeteer
Chrome) hangs at ``Page.screenshot`` under the current load, while Firefox
captures in ~0.2 s. Layout differences between the two engines are irrelevant
here because the boxes come from the same engine that drew the pixels.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import pathlib
import sys

from playwright.async_api import Page, async_playwright

from browser_agent.recipes._candidates import CLICK_BASE, PICKER_CAP, TYPE_BASE, extract_candidates

from laya_pick_bench import FIXTURES, Fixture

VIEWPORT = {"width": 412, "height": 915}
SCALE = 2


async def _candidate_boxes(page: Page, cands) -> list[dict]:
    """Each candidate line with the box of the element ``nth(binds[j])`` binds."""
    out = []
    for j, bind in enumerate(cands.binds):
        box = await cands.locator.nth(bind).bounding_box()
        out.append({"line": j, "text": cands.lines[j], "ident": cands.idents[j], "bind": bind, "box": box})
    return out


async def _target_boxes(page: Page, fx: Fixture) -> list[dict]:
    """Ground truth: boxes of every element whose text, href or placeholder names the target."""
    out = []
    count = await page.locator(fx.base).count()
    for i in range(count):
        el = page.locator(fx.base).nth(i)
        try:
            text = (await el.inner_text(timeout=2000)).strip()
            href = await el.get_attribute("href") or ""
            ph = await el.get_attribute("placeholder") or ""
        except Exception:
            continue
        aria = await el.get_attribute("aria-label") or ""
        if any(marker in text or marker in href or marker in ph or marker in aria for marker in fx.expect_any):
            out.append({"text": text[:80], "href": href[:80], "ph": ph[:80], "box": await el.bounding_box()})
    return out


async def main(out_dir: pathlib.Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = 0
    async with async_playwright() as p:
        browser = await p.firefox.launch(headless=True)
        for n, fx in enumerate(FIXTURES):
            ctx = await browser.new_context(viewport=VIEWPORT, device_scale_factor=SCALE)
            page = await ctx.new_page()
            mode = "type" if fx.base == TYPE_BASE else "click"
            await page.set_content(fx.html)
            await page.wait_for_load_state()
            d = out_dir / f"{n:02d}-{fx.name}"
            d.mkdir(exist_ok=True)
            await page.screenshot(path=str(d / "screenshot.png"), full_page=False)
            cands = await extract_candidates(page, fx.base, PICKER_CAP, mode=mode)
            (d / "dom.json").write_text(json.dumps(await _candidate_boxes(page, cands), indent=1))
            targets = await _target_boxes(page, fx)
            if not targets and cands.binds:
                # A type fixture names its field in the goal only; the first
                # field candidate is the target the bench itself picks.
                targets = [{"text": cands.lines[0], "box": await cands.locator.nth(cands.binds[0]).bounding_box()}]
            if not targets:
                print(f"WARN {fx.name}: fixture labels matched no element; excluded from scoring")
            (d / "targets.json").write_text(json.dumps(targets, indent=1))
            (d / "meta.json").write_text(
                json.dumps(
                    {"name": fx.name, "goal": fx.goal, "mode": mode, "viewport": VIEWPORT, "scale": SCALE},
                    indent=1,
                )
            )
            samples += 1
            await ctx.close()
        await browser.close()
    print(f"corpus: {samples} samples in {out_dir}")
    return 0


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "corpus")
    sys.exit(asyncio.run(main(target)))
