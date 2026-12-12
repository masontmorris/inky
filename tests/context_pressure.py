"""Fill a small real KV pool, then verify eviction, reuse and overflow recovery."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
os.environ["INKY_CTX"] = "1024"
from threading import Event

from engine import InklingLoomEngine, SampleParams

engine = InklingLoomEngine()
engine.load_model()
try:
    model = engine.model
    assert model.shared and model.limit == 1024 and model.batched
    texts = [
        word + " in winter" * 165 for word in ("First", "Second", "Third", "Fourth")
    ]
    for text in texts:
        probe = engine.probe_next_tokens(text)
        assert probe["cachedTokens"] == 0
    assert len(engine.prefix_cache) < len(texts)
    assert engine.probe_next_tokens(texts[-1])["cachedTokens"] == probe["promptTokens"]
    assert engine.probe_next_tokens(texts[0])["cachedTokens"] == 0
    prompt = " wind" * 820
    params = SampleParams(n=4, max_tokens=5, temperature=0)

    def branch():
        events = list(engine.generate_branches_stream(prompt, params, Event()))
        assert events[-1]["totalTokens"] == 20
        return [[i["tokenId"] for i in row["items"]] for row in events[1:-1]]

    first = branch()
    edit = engine.probe_next_tokens(" wind" * 819 + " rain")
    assert edit["cachedTokens"] == 768, edit["cachedTokens"]
    assert all(len(set(row)) == 1 for row in first)
    assert first == branch()
    try:
        list(engine.generate_loop_race_stream(prompt, params, Event()))
    except ValueError as exc:
        assert "shared tokens" in str(exc)
    else:
        raise AssertionError("Oversized race should be rejected before decoding")
    assert first == branch()
    print("PASS eviction, cache hits, shared prompt, overflow recovery")
finally:
    engine.model.close()
