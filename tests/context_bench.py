"""Measure complete four-way SSE responses and steady decode separately."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
os.environ["INKLING_LAZY_LOAD"] = "1"
from server import app, engine

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("lengths", type=int, nargs="+")
parser.add_argument("--steps", type=int, default=16)
parser.add_argument("--warm-runs", type=int, default=1)
args = parser.parse_args()
story = (
    "The last train had already left when Mara reached the station. "
    "On the bench she found an envelope addressed to her in her own handwriting. "
    "She held it up to the light, wondering what she had forgotten.\n"
)


def measure(length, steps):
    tokens = engine.encode_prompt(story * (length // 10 + 2))[:length]
    prompt = b"".join(engine.model.piece(i) for i in tokens).decode()
    assert engine.encode_prompt(prompt) == tokens
    start = time.perf_counter()
    response = client.post(
        "/api/generate",
        json={
            "n": 4,
            "prompt": prompt,
            "seed": 47,
            "maxTokens": steps,
            "temperature": 0.85,
            "minP": 0.03,
            "topP": 0.95,
        },
    )
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    events = [
        json.loads(s[6:]) for s in response.text.splitlines() if s.startswith("data: ")
    ]
    meta, *rows, done = events
    assert done["type"] == "done" and done["batched"] and not done["cancelled"], done
    assert meta["promptTokens"] == length and done["totalTokens"] == 4 * steps
    assert len(rows) == steps and all(len(r["items"]) == 4 for r in rows)
    assert all(i["finishReason"] == "length" for i in rows[-1]["items"])
    return {
        "limit": engine.model.limit,
        "prompt": length,
        "cached": meta["cachedTokens"],
        "prefill_ms": meta["prefillMs"],
        "total_s": round(elapsed, 3),
        "aggregate_tps": done["tokensPerSec"],
        "steps": steps,
        "gpu_gib": engine.get_status()["peakMemoryGb"],
    }


with TestClient(app) as client:
    engine.load_model()
    measure(30, 4)
    for length in args.lengths:
        engine.prefix_cache.clear()
        for expected in [0] + [length] * args.warm_runs:
            result = measure(length, args.steps)
            assert result["cached"] == expected
            print(json.dumps(result), flush=True)
