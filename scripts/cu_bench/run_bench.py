"""Score perception arms on the computer-use corpus.

Every arm sees ONE sample the way it will see it in production and answers with
a click point. Scoring is point-in-box against the ground-truth target boxes
from ``build_corpus.py``; a sample with several valid targets counts as correct
when the point lands in any of them (the duplicate-Buy fixture is the reason).

Arms:

- ``dom``      — the DOM candidate lines, deepseek-v4.1-flash picks an index
                 (the shipped picker contract; the latency baseline).
- ``ocr``      — RapidOCR on the screenshot; its text pieces are the numbered
                 candidates and the same model picks an index. This is the
                 pixel arm that runs on CPU with no GPU contention.
- ``gemma-e4b``— the raw screenshot to a vision model on the local 5500 XT
                 (Gemma 4 E4B, already resident) which answers a box.

A point is a ``(x, y)`` in screenshot pixels; a picked index is resolved to its
candidate box's centre. Usage:

    python scripts/cu_bench/run_bench.py --arm dom --corpus /mnt/2/cu-bench/corpus
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import re
import sys
import time

import httpx

LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8001/v1/chat/completions")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-v4.1-flash")
LLM_KEY = os.environ.get("LLM_API_KEY", "")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11435/api/chat")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e4b")

_SYSTEM = (
    "You pick which numbered page element to activate to accomplish a goal. "
    "Answer with ONLY the element number (an integer). No other text.\n"
    "Rules:\n"
    "- Pick by exact label match against the goal when one exists; otherwise the "
    "element whose text best names the goal's object.\n"
    "- Never pick a control whose state already satisfies the goal."
)


def _ask_llm(goal: str, lines: list[str], op: str) -> tuple[int | None, float]:
    body = {
        "model": LLM_MODEL,
        "temperature": 0,
        "max_tokens": 8,
        "client_id": "cu-bench",
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {
                "role": "user",
                "content": f"Page goal: {goal}\nOperation: {op}\nCandidates:\n" + "\n".join(lines)
                + "\n\nAnswer with the number only.",
            },
        ],
    }
    t = time.time()
    r = httpx.post(LLM_URL, json=body, timeout=60, headers={"Authorization": f"Bearer {LLM_KEY}", "x-llm-source": "cu-bench"})
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\d+", text or "")
    return (int(m.group()) if m else None), time.time() - t


def _centre(box: dict | None) -> tuple[float, float] | None:
    if not box:
        return None
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _inside(p: tuple[float, float], t: dict) -> bool:
    b = t["box"]
    return bool(b) and b["x"] <= p[0] <= b["x"] + b["width"] and b["y"] <= p[1] <= b["y"] + b["height"]


def _scale_targets(targets: list[dict], scale: float) -> list[dict]:
    out = []
    for t in targets:
        b = t["box"]
        out.append({**t, "box": {k: v * scale for k, v in b.items()}})
    return out


# --- arms --------------------------------------------------------------------


def arm_dom(sample: pathlib.Path, meta: dict) -> tuple[tuple[float, float] | None, float, str]:
    dom = json.loads((sample / "dom.json").read_text())
    lines = [c["text"] for c in dom]
    idx, secs = _ask_llm(meta["goal"], lines, meta["mode"])
    if idx is None or not 0 <= idx < len(dom):
        return None, secs, "<no pick>"
    return _centre(dom[idx]["box"]), secs, dom[idx]["text"]


_OCR = None


def _ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR = RapidOCR()
    return _OCR


def arm_ocr(sample: pathlib.Path, meta: dict) -> tuple[tuple[float, float] | None, float, str]:
    t0 = time.time()
    res, _ = _ocr()(str(sample / "screenshot.png"))
    boxes = []
    for quad, text, score in res or []:
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        boxes.append({"text": text, "score": score, "x": min(xs), "y": min(ys), "w": max(xs) - min(xs), "h": max(ys) - min(ys)})
    if not boxes:
        return None, time.time() - t0, "<no OCR boxes>"
    ocr_secs = time.time() - t0
    lines = [f"{i}. '{b['text']}'" for i, b in enumerate(boxes)]
    idx, llm_secs = _ask_llm(meta["goal"], lines, meta["mode"])
    total = ocr_secs + llm_secs
    if idx is None or not 0 <= idx < len(boxes):
        return None, total, "<no pick>"
    b = boxes[idx]
    return (b["x"] + b["w"] / 2, b["y"] + b["h"] / 2), total, f"ocr:{b['text']} ({ocr_secs:.2f}s ocr)"


def arm_gemma(sample: pathlib.Path, meta: dict) -> tuple[tuple[float, float] | None, float, str]:
    from PIL import Image

    img = Image.open(sample / "screenshot.png")
    prompt = (
        f"Goal: {meta['goal']} ({meta['mode']} operation). "
        "Give the click point for the element that accomplishes it, in image pixel "
        "coordinates. Answer with exactly one line: x,y"
    )
    body = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "options": {"temperature": 0},
        "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode((sample / "screenshot.png").read_bytes()).decode()]}],
    }
    t = time.time()
    r = httpx.post(OLLAMA_URL, json=body, timeout=300)
    r.raise_for_status()
    text = r.json().get("message", {}).get("content", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*[, ]\s*(\d+(?:\.\d+)?)", text)
    return ((float(m.group(1)), float(m.group(2))) if m else None), time.time() - t, f"gemma:{text.strip()[:40]}"


_ELEMENTS = (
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


def _point_for_choice(raw: str, sample: pathlib.Path, scale: float) -> tuple[tuple[float, float] | None, str]:
    """Map a short choice to a point: a target box's centre, or x,y if the model gave one."""
    raw = raw.strip().lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*[, ]\s*(\d+(?:\.\d+)?)", raw)
    if m and "element:" not in raw:
        # A model's own coordinates are in screenshot pixels; targets are CSS px.
        return (float(m.group(1)) / scale, float(m.group(2)) / scale), raw
    # A chosen element's box is recorded in CSS pixels, the same space as targets.
    targets = json.loads((sample / "targets.json").read_text())
    for t in targets:
        label = (t.get("text") or t.get("ph") or t.get("href") or "").lower()
        if label and (label in raw or any(w in raw for w in label.split() if len(w) > 3)):
            c = _centre(t["box"])
            if c:
                return c, raw
    return None, raw


def _arm_llamacpp(model_file: str, mmproj_file: str, port: int):
    """A llama.cpp mtmd arm against a running ``llama-server``.

    One server, loaded once — a 3 GB model reloaded per sample costs ~80 s and
    would dominate every number in the table. The server is started on demand
    and killed on exit.
    """
    import atexit
    import subprocess

    base = f"http://127.0.0.1:{port}"
    if os.environ.get("CU_SERVER_URL"):
        base = os.environ["CU_SERVER_URL"]
    else:
        server_bin = os.environ.get("LLAMACPP_SERVER", "/home/nils/programing/llama.cpp/build-vk/bin/llama-server")
        env = dict(os.environ, GGML_VK_VISIBLE_DEVICES=os.environ.get("CU_GPU", "0"))
        proc = subprocess.Popen(
            [server_bin, "-m", model_file, "--mmproj", mmproj_file, "--port", str(port),
             "-ngl", "99", "-c", "8192", "--no-warmup", "--jinja"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=env,
        )
        atexit.register(proc.terminate)
        for _ in range(600):
            try:
                if httpx.get(base + "/health", timeout=2).json().get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(2)

    def run(sample: pathlib.Path, meta: dict) -> tuple[tuple[float, float] | None, float, str]:
        prompt = (
            f"Goal: {meta['goal']}\nElements:\n{_ELEMENTS}\n"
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
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                        + base64.b64encode((sample / "screenshot.png").read_bytes()).decode()}},
                ],
            }],
        }
        t = time.time()
        r = httpx.post(base + "/v1/chat/completions", json=body, timeout=300)
        r.raise_for_status()
        raw = r.json()["choices"][0]["message"].get("content") or ""
        point, picked = _point_for_choice(raw, sample, meta["scale"])
        return point, time.time() - t, f"{os.path.basename(model_file)}:{picked[:40]}"

    return run


ARMS = {"dom": arm_dom, "ocr": arm_ocr, "gemma-e4b": arm_gemma}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS) + ["qwen3.5-4b", "holo1.5-7b"])
    ap.add_argument("--model-dir", default="/mnt/2/cu-bench/models")
    ap.add_argument("--corpus", default="/mnt/2/cu-bench/corpus")
    ap.add_argument("--out", default=None, help="JSONL of every decision (for review)")
    args = ap.parse_args()

    corpus = pathlib.Path(args.corpus)
    mdl = pathlib.Path(args.model_dir)
    if args.arm == "qwen3.5-4b":
        arm = _arm_llamacpp(str(mdl / "Qwen3.5-4B-Q4_K_M.gguf"), str(mdl / "mmproj-Qwen3.5-4B-Q8_0.gguf"), 18080)
    elif args.arm == "holo1.5-7b":
        arm = _arm_llamacpp(str(mdl / "Holo1.5-7B.Q4_K_M.gguf"), str(mdl / "Holo1.5-7B.mmproj-Q8_0.gguf"), 18081)
    else:
        arm = ARMS[args.arm]
    rows = []
    for sample in sorted(p for p in corpus.iterdir() if p.is_dir()):
        meta = json.loads((sample / "meta.json").read_text())
        targets = json.loads((sample / "targets.json").read_text())
        if not targets:
            print(f"skip {meta['name']}: no ground truth")
            continue
        if args.arm in ("ocr", "gemma-e4b"):
            targets = _scale_targets(targets, meta["scale"])
        try:
            point, secs, detail = arm(sample, meta)
        except Exception as e:  # a broken arm must not stop the sweep
            point, secs, detail = None, 0.0, f"ERROR {e}"
        ok = point is not None and any(_inside(point, t) for t in targets)
        rows.append(
            {
                "sample": meta["name"],
                "arm": args.arm,
                "correct": ok,
                "point": point,
                "seconds": round(secs, 3),
                "detail": detail,
            }
        )
        if args.out:  # per-row, so a killed sweep still leaves its partial results
            with open(args.out, "a") as f:
                f.write(json.dumps(rows[-1]) + "\n")
        print(f"{meta['name']:22} {'OK ' if ok else 'MISS'} {secs:6.2f}s  {detail[:60]}")

    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    avg = sum(r["seconds"] for r in rows) / n if n else 0.0
    print(f"\n{args.arm}: {correct}/{n} correct ({correct / n:.0%}) | {avg:.2f}s avg")
    if args.out:
        pathlib.Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return 0 if correct == n else 1


if __name__ == "__main__":
    sys.exit(main())
