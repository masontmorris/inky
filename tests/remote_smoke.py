"""Run after pack-client.ps1 with Tailscale connected. Uses disposable tree storage."""

import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def free_port(host):
    with socket.socket() as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def main():
    host = subprocess.check_output(["tailscale", "ip", "-4"], text=True).splitlines()[0]
    port = free_port(host)
    local = free_port("127.0.0.1")
    key = secrets.token_urlsafe(18)
    os.environ.update(
        INKY_REMOTE_MODE="server", INKY_PAIR_KEY=key, INKLING_LAZY_LOAD="1"
    )
    import server

    cancelled = threading.Event()

    def stream(prompt, params, cancel):
        yield {"type": "step"}
        if cancel.wait(8):
            cancelled.set()
        yield {"type": "done"}

    with tempfile.TemporaryDirectory() as tmp:
        server.store.DATA_DIR = Path(tmp)
        with zipfile.ZipFile(ROOT / "inky-client.zip") as bundle:
            bundle.extractall(tmp)
        api = uvicorn.Server(
            uvicorn.Config(server.app, host=host, port=port, log_level="warning")
        )
        thread = threading.Thread(target=api.run, daemon=True)
        thread.start()
        env = dict(os.environ, INKY_CLIENT_PORT=str(local))
        del env["INKY_PAIR_KEY"]
        client = subprocess.Popen(
            ["node", "client.mjs", f"{host}:{port}"], cwd=tmp, env=env
        )
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{local}", trust_env=False
            ) as c:
                for _ in range(80):
                    try:
                        if c.get("/api/status").status_code == 401:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(0.1)
                else:
                    raise RuntimeError("Expected pairing challenge")
                assert c.get(f"http://{host}:{port}/").status_code == 404
                assert c.get("/").status_code == 200
                assert c.get("/", headers={"Host": "other.invalid"}).status_code == 403
                assert (
                    c.get("/", headers={"Origin": "https://other.invalid"}).status_code
                    == 403
                )
                assert c.post("/api/generate", content="bad").status_code == 401
                assert (
                    c.get(
                        "/api/trees", headers={"Authorization": "Bearer wrong"}
                    ).status_code
                    == 401
                )
                c.headers["Authorization"] = "Bearer " + key
                tree = (
                    c.post("/api/trees", json={"title": "test", "rootText": "Hello"})
                    .raise_for_status()
                    .json()
                )
                path = "/api/trees/" + tree["id"]
                tree["title"] = "saved"
                c.put(path, json=tree).raise_for_status()
                assert c.get(path).json()["title"] == "saved"
                c.delete(path).raise_for_status()
                assert c.get(path).status_code == 404
                assert (
                    c.get("/api/status").raise_for_status().json()["status"] == "idle"
                )
                if "--model" in sys.argv:
                    server.gpu_executor.submit(server.engine.load_model).result(
                        timeout=180
                    )
                    with c.stream(
                        "POST",
                        "/api/generate",
                        timeout=60,
                        json={
                            "prompt": "The river",
                            "n": 2,
                            "maxTokens": 8,
                            "temperature": 0,
                        },
                    ) as r:
                        events = [
                            line
                            for line in r.raise_for_status().iter_lines()
                            if line.startswith("event:")
                        ]
                    assert events == ["event: meta"] + ["event: step"] * 8 + [
                        "event: done"
                    ], events
                server.engine.generate_branches_stream = stream
                server.engine.status = "ready"
                with c.stream("POST", "/api/generate", json={"prompt": "Hello"}) as r:
                    assert next(r.raise_for_status().iter_lines()) == "event: step"
                assert cancelled.wait(3), "Disconnect did not reach the worker"
        finally:
            client.terminate()
            client.wait(timeout=5)
            api.should_exit = True
            thread.join(timeout=5)
    print("Remote client smoke test passed")


if __name__ == "__main__":
    main()
