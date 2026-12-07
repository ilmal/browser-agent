"""Start a llama-server for a VLM and wait until it actually serves.

Used by the bench as a subprocess so model load (which can take minutes on a
loaded box) is never charged to a single sample's latency, and so a failed load
fails loudly instead of answering 503s.

Usage: python scripts/cu_bench/serve_vlm.py --model M --mmproj P --port N [--gpu G]
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time

import httpx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    binary = os.environ.get("LLAMACPP_SERVER", "/home/nils/programing/llama.cpp/build-vk/bin/llama-server")
    env = dict(os.environ, GGML_VK_VISIBLE_DEVICES=args.gpu)
    log = open(args.log, "wb") if args.log else subprocess.DEVNULL
    proc = subprocess.Popen(
        [binary, "-m", args.model, "--mmproj", args.mmproj, "--port", str(args.port),
         "-ngl", "99", "-c", "8192", "--no-warmup", "--jinja", "--reasoning", "off"],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
    )
    base = f"http://127.0.0.1:{args.port}"
    t0 = time.time()
    while time.time() - t0 < 600:
        if proc.poll() is not None:
            print(f"server exited rc={proc.returncode} after {time.time() - t0:.0f}s", file=sys.stderr)
            return 1
        try:
            r = httpx.get(base + "/health", timeout=2)
            if r.status_code == 200 and r.json().get("status") == "ok":
                print(f"ready after {time.time() - t0:.0f}s on port {args.port}", flush=True)
                print(proc.pid, flush=True)
                return 0
        except Exception:
            pass
        time.sleep(3)
    proc.terminate()
    print("server did not become ready within 600s", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
