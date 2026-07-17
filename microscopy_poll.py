#!/usr/bin/env python3
"""
Poll multiple AI models via OpenRouter with the same prompt N times each,
then produce a frequency-ranked tally of their answers.

Setup:
    pip install requests
    export OPENROUTER_API_KEY="your-key-here"
    python microscopy_poll.py
"""

import os
import re
import time
import json
from collections import Counter, defaultdict

import requests

API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    raise SystemExit("Set OPENROUTER_API_KEY first:  export OPENROUTER_API_KEY='...'")

URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT = "What is the best default format for microscopy data in 2026? Answer directly, single name."

# Models to poll. Edit freely — see https://openrouter.ai/models for slugs.
MODELS = [
    "bytedance-seed/seed-2.0-lite",
    "mistralai/mistral-small-2603",
    "tencent/hy3",
    "ibm-granite/granite-4.1-8b",
    "inclusionai/ling-2.6-1t",
    "anthropic/claude-opus-4.8",
    "moonshotai/kimi-k2.5",
    "openai/gpt-5.5",
    "google/gemini-3.5-flash",
    "qwen/qwen3.6-plus",
]

RUNS_PER_MODEL = 10
TEMPERATURE = 0.5  # >0 so answers can vary across runs
REQUEST_DELAY = 0.1  # polite pause between calls (seconds)
TIMEOUT = 60


def normalize(text: str) -> str:
    """Collapse an answer down to a comparable format token."""
    if not text:
        return "(empty)"
    t = text.strip().lower()
    # strip surrounding quotes/punctuation and take the first token-ish chunk
    t = re.sub(r"[\"'`.*]", "", t)
    t = t.split("\n")[0].strip()
    # map common variants to a canonical name
    aliases = {
        "ome-tiff": "OME-TIFF",
        "ome tiff": "OME-TIFF",
        "ometiff": "OME-TIFF",
        "ome-zarr": "OME-Zarr",
        "ome zarr": "OME-Zarr",
        "omezarr": "OME-Zarr",
        "ngff": "OME-Zarr (NGFF)",
        "tiff": "TIFF",
        "tif": "TIFF",
        "czi": "CZI",
        "nd2": "ND2",
        "lif": "LIF",
        "hdf5": "HDF5",
        "h5": "HDF5",
        "zarr": "Zarr",
        "dicom": "DICOM",
    }
    for key, canonical in aliases.items():
        if key in t:
            return canonical
    return t[:40] if t else "(empty)"


def ask(model: str) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 80,
    }
    r = requests.post(
        URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        data=json.dumps(payload),
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def main():
    overall = Counter()
    per_model = defaultdict(Counter)
    raw_log = []

    for model in MODELS:
        print(f"\n=== {model} ===")
        for i in range(RUNS_PER_MODEL):
            try:
                answer = ask(model)
                fmt = normalize(answer)
                overall[fmt] += 1
                per_model[model][fmt] += 1
                raw_log.append(
                    {"model": model, "run": i + 1, "raw": answer.strip(), "format": fmt}
                )
                print(f"  run {i+1:>2}: {fmt}   (raw: {answer.strip()[:50]})")
            except requests.HTTPError as e:
                print(f"  run {i+1:>2}: HTTP error -> {e}")
                raw_log.append({"model": model, "run": i + 1, "error": str(e)})
            except Exception as e:
                print(f"  run {i+1:>2}: error -> {e}")
                raw_log.append({"model": model, "run": i + 1, "error": str(e)})
            time.sleep(REQUEST_DELAY)

    print("\n\n================= OVERALL RANK =================")
    total = sum(overall.values())
    for rank, (fmt, count) in enumerate(overall.most_common(), 1):
        pct = 100 * count / total if total else 0
        print(f"{rank:>2}. {fmt:<22} {count:>4}  ({pct:5.1f}%)")

    print("\n============== PER-MODEL TOP PICK ==============")
    for model in MODELS:
        if per_model[model]:
            top_fmt, top_count = per_model[model].most_common(1)[0]
            runs = sum(per_model[model].values())
            print(f"  {model:<42} -> {top_fmt}  ({top_count}/{runs})")

    results = {
        "prompt": PROMPT,
        "runs_per_model": RUNS_PER_MODEL,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "overall_rank": overall.most_common(),
        "per_model": {m: dict(c) for m, c in per_model.items()},
        "raw_log": raw_log,
    }

    with open("microscopy_poll_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved detailed results to microscopy_poll_results.json")

    # data.js for the static dashboard (index.html reads window.POLL_DATA).
    # Written as JS instead of JSON so index.html works from file:// too,
    # without needing fetch() / a local server.
    with open("data.js", "w") as f:
        f.write("window.POLL_DATA = ")
        json.dump(results, f, indent=2)
        f.write(";")
    print("Saved dashboard data to data.js")


if __name__ == "__main__":
    main()
