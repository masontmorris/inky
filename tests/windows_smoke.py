"""Run against the compiled DLL and INKY_MODEL. Uses no tree writes."""

import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
os.environ["INKLING_LAZY_LOAD"] = "1"
from engine import RawStreamDetokenizer, SampleParams
from server import app, engine

prompt = "Winter came early this year"


def post(route, **body):
    response = client.post("/api/" + route, json=body)
    response.raise_for_status()
    return response.json()


def generate(**options):
    response = client.post(
        "/api/generate", json=dict(prompt=prompt, maxTokens=3, temperature=0, **options)
    )
    response.raise_for_status()
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert [e["type"] for e in events] == ["meta", "step", "step", "step", "done"], (
        events[-1]
    )
    assert all(len(e["items"]) == 4 for e in events[1:-1])
    assert events[-1]["totalTokens"] == 12
    return events


with TestClient(app) as client:
    assert client.get("/").status_code == 200
    engine.load_model()
    assert client.get("/api/status").json()["status"] == "ready"
    m = engine.model
    text = "a 🫠 界\n"
    detok = RawStreamDetokenizer(m)
    assert "".join(detok.add_token(t) for t in m.encode(text)) == text
    ids = engine.encode_prompt(prompt)
    with engine._request():
        root = engine._prefill(ids, 3)[0]
        for i in range(1, 4):
            m.copy(0, i)
        batch = m.decode(3, [0, 1, 2, 3], [31, 32, 33, 34])
        for i in range(4):
            m.copy(-1, 4)
            m.decode(3, [4], ids)
            single = m.decode(3, [4], [31 + i])[0]
            kl = float(np.exp(single) @ (single - batch[i]))
            print("lane", i, "KL in nats", kl)
            assert kl < 0.002 and batch[i].argmax() == single.argmax()
        for lane in range(4):
            engine._prefill(ids, 3, lane)
        same = m.decode(3, [0, 1, 2, 3], [31] * 4)
        np.testing.assert_allclose(same, np.repeat(same[:1], 4, axis=0), atol=1e-4)
    print("PASS UTF-8 and four-way logits vs independent decode")
    lens = post("probe", prompt=prompt, loopLens=True)["passes"]
    assert [row["numPasses"] for row in lens] == [1, 2, 3]
    assert all(row["entropy"] > 0 for row in lens)
    assert post("probe", prompt=prompt)["cachedTokens"] == len(ids)
    main = generate()
    assert main[-1]["batched"] == m.batched
    print("Batched decode:", m.batched)
    assert main[1]["items"][0]["tokenId"] == lens[2]["topK"][0]["id"]
    forced = lens[2]["topK"][1]["id"]
    fork = generate(forcedFirstTokenId=forced)
    assert all(i["tokenId"] == forced for i in fork[1]["items"])
    steered = generate(loopAlpha=-1)
    one = generate(numPasses=1)
    assert [e["items"][0]["tokenId"] for e in steered[1:-1]] == [
        e["items"][0]["tokenId"] for e in one[1:-1]
    ]
    print("PASS SSE, cache reuse, forced fork and steering")
    race = generate(mode="loop_race")
    assert race[0]["passLevels"] == [1, 2, 3, 4]
    for index, item in enumerate(race[1]["items"]):
        assert item["numPasses"] == index + 1
        single = post("probe", prompt=prompt, numPasses=index + 1)
        assert item["tokenId"] == single["topK"][0]["id"]
        separate = generate(numPasses=index + 1)
        assert [e["items"][index]["tokenId"] for e in race[1:-1]] == [
            e["items"][0]["tokenId"] for e in separate[1:-1]
        ]
    horizon = post("horizon", prompt=prompt, k=4, rolloutTokens=3)
    assert len(horizon["items"]) == 4
    assert horizon["items"][1]["tokenIds"] == [
        e["items"][0]["tokenId"] for e in fork[1:-1]
    ]
    diff = post("loop-diff", prefix=prompt, tokenIds=[forced, 31])["tokens"]
    assert abs(diff[0]["klBits"] - horizon["klBits"]) < 0.001
    assert diff[0]["p3Prob"] == lens[2]["topK"][1]["prob"]
    assert post("cone", prompt=prompt, depth=2)["children"][0]["tokenId"] == int(
        root.argmax()
    )
    assert post("cache/clear")["prefixCacheEntries"] == 0
    assert post("probe", prompt=prompt)["cachedTokens"] == 0
    cancel = threading.Event()
    stream = engine.generate_branches_stream(prompt, SampleParams(), cancel)
    assert next(stream)["type"] == "meta"
    cancel.set()
    assert list(stream)[-1]["cancelled"]
    print("PASS race, Lookahead, KL, cone, cache clearing and cancellation")
    long_prompt = " winter" * 140
    cold = post("probe", prompt=long_prompt)
    assert cold["promptTokens"] > 128
    warm = post("probe", prompt=long_prompt + " wind")
    assert warm["cachedTokens"] == cold["promptTokens"]
    assert post("probe", prompt=prompt, numPasses=6)["numPasses"] == 6
    print("PASS multi-chunk prefill, prefix extension and six passes")
    print("llama device buffers in GiB", engine.get_status()["peakMemoryGb"])
