#!/usr/bin/env python3
"""Diagnostic (not part of the four steps): why is prefill slow when several slots prefill in the same batch?

For each config: start llama-server -np 2, warm both slots with the shared 3k prefix, then send pairs of requests
at the same instant (both slots prefill ~40 new tokens in ONE batch) and pairs sent one after the other.
Compare llama-server's own prompt_ms. Environment switches (GGML_VK_DISABLE_F16) are set per config.

  python tools/diag_multiseq.py --model models/Qwen3-1.7B-Q4_K_M.gguf
Output: results/extra/diag_multiseq.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from servekit.client import complete  # noqa: E402
from servekit.prompts import load_prompt  # noqa: E402
from servekit.server import llama_server, version  # noqa: E402

CONFIGS = [
    {"name": "f16 off (GGML_VK_DISABLE_F16=1), -fa auto", "env": {"GGML_VK_DISABLE_F16": "1"}, "extra": []},
    {"name": "f16 off, -fa off", "env": {"GGML_VK_DISABLE_F16": "1"}, "extra": ["-fa", "off"]},
    {"name": "f16 off, --kv-unified", "env": {"GGML_VK_DISABLE_F16": "1"}, "extra": ["--kv-unified"]},
    {"name": "f16 on (mặc định), -fa auto", "env": {}, "extra": []},
    {"name": "f16 on, -fa off", "env": {}, "extra": ["-fa", "off"]},
]


def payload(i: int) -> dict:
    return {"prompt": load_prompt(i), "n_predict": 8, "ignore_eos": True, "temperature": 0, "cache_prompt": True}


async def pair(url: str, i: int, together: bool) -> list[dict]:
    if together:
        rs = await asyncio.gather(complete(url, payload(i), 120), complete(url, payload(i + 1), 120))
    else:
        rs = [await complete(url, payload(i), 120), await complete(url, payload(i + 1), 120)]
    return [{"prompt_n": r.timings.get("prompt_n"), "cache_n": r.timings.get("cache_n"), "prompt_ms": r.timings.get("prompt_ms"),
             "ttft_s": r.ttft} for r in rs]


async def measure(url: str, reps: int) -> dict:
    for k in range(2):  # warm-up: the shared prefix into both slots
        await asyncio.gather(complete(url, payload(900 + 2 * k), 300), complete(url, payload(901 + 2 * k), 300))
    out = {}
    for together in (False, True):
        rows = []
        for j in range(reps):
            rows += await pair(url, 100 + 10 * j + (5 if together else 0), together)
        out["together" if together else "one_by_one"] = {
            "prompt_ms_median": statistics.median(r["prompt_ms"] for r in rows),
            "prompt_n_median": statistics.median(r["prompt_n"] for r in rows),
            "cache_n_median": statistics.median(r["cache_n"] for r in rows), "rows": rows}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--port", type=int, default=8793)
    a = ap.parse_args()
    results = []
    base_env = dict(os.environ)
    for c in CONFIGS:
        os.environ.clear()
        os.environ.update(base_env)
        os.environ.pop("GGML_VK_DISABLE_F16", None)
        os.environ.update(c["env"])
        log = ROOT / "results" / "logs" / f"diag-{len(results)}.log"
        with llama_server(a.model, a.port, 8192, 2, c["extra"], log=log) as (url, argv):
            m = asyncio.run(measure(url, a.reps))
        results.append({**c, "argv": [Path(argv[0]).name] + argv[1:], **m})
        print(f"{c['name']:<45} lần lượt {m['one_by_one']['prompt_ms_median']:8.0f} ms   cùng lúc {m['together']['prompt_ms_median']:8.0f} ms"
              f"   (prompt_n ~{m['together']['prompt_n_median']:.0f}, cache_n ~{m['together']['cache_n_median']:.0f})")
    os.environ.clear()
    os.environ.update(base_env)
    out = ROOT / "results" / "extra" / "diag_multiseq.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"engine": f"llama.cpp {version()}", "model": Path(a.model).name, "np": 2, "ctx": 8192,
                               "configs": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
