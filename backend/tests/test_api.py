import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from memo import config
from memo.api import main as api

from .fakes import FakeLLM


@pytest.fixture
def client(tmp_path, monkeypatch):
    config.set_settings(config.Settings(data_dir=tmp_path))
    fake = FakeLLM()
    monkeypatch.setattr(api, "build_models", lambda s: {r: fake for r in ("generator", "executive", "memory", "judge")})
    monkeypatch.setattr(api, "memory_model_for", lambda p: fake)
    with TestClient(api.app) as c:
        yield c
    config.set_settings(None)


def wait_job(client, jid, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] not in ("pending", "running"):
            return j
        time.sleep(0.05)
    raise TimeoutError(jid)


def test_full_flow(client):
    pid = client.post("/api/projects", json={"name": "demo"}).json()["id"]

    docs = "\n".join(
        json.dumps(d)
        for d in [
            {"id": "d1", "title": "Eiffel Tower", "text": "The Eiffel Tower is in Paris."},
            {"id": "d2", "title": "Paris", "text": "Paris is the capital of France."},
            {"id": "d3", "title": "Gustave Eiffel", "text": "Gustave Eiffel was born in Dijon."},
        ]
    )
    r = client.post(
        f"/api/projects/{pid}/documents",
        files=[
            ("files", ("c.jsonl", io.BytesIO(docs.encode()), "application/json")),
            ("files", ("note.txt", io.BytesIO(b"The Louvre is a museum in Paris."), "text/plain")),
        ],
    )
    assert r.status_code == 200 and r.json()["added"] == 4
    assert client.put(f"/api/projects/{pid}/groups", json=[["d1", "d2", "d3"]]).status_code == 200
    assert client.put(f"/api/projects/{pid}/groups", json=[["nope"]]).status_code == 400

    evalset = "\n".join(
        json.dumps(x)
        for x in [
            {
                "id": "q1",
                "question": "Who built the Eiffel Tower?",
                "answer": "Gustave Eiffel",
                "supporting_doc_ids": ["d1"],
            },
            {"id": "q2", "question": "What is the capital of France?", "answers": ["Paris"]},
        ]
    )
    r = client.post(f"/api/projects/{pid}/eval-set", files={"file": ("e.jsonl", io.BytesIO(evalset.encode()))})
    assert r.json()["n_eval"] == 2

    job = client.post(f"/api/projects/{pid}/synthesis", json={}).json()
    job = wait_job(client, job["id"])
    assert job["status"] == "completed", job
    qa = client.get(f"/api/projects/{pid}/qa", params={"limit": 5}).json()
    assert qa["total"] > 0 and len(qa["items"]) <= 5
    assert client.get(f"/api/projects/{pid}/qa", params={"step": "4"}).json()["total"] > 0

    r = client.post(
        f"/api/projects/{pid}/ask", json={"question": "Who built it?", "method": "memo", "gold": ["Gustave Eiffel"]}
    )
    assert r.status_code == 200 and r.json()["correct"] is True

    job = client.post(
        f"/api/projects/{pid}/evaluations", json={"methods": ["memo", "bm25", "no_context"], "n_runs": 1}
    ).json()
    job = wait_job(client, job["id"])
    assert job["status"] == "completed", job
    evals = client.get(f"/api/projects/{pid}/evaluations").json()
    full = client.get(f"/api/projects/{pid}/evaluations/{evals[0]['id']}").json()
    assert full["summary"]["memo"]["n"] == 2 and len(full["results"]) == 6

    summary = client.get(f"/api/projects/{pid}").json()
    assert summary["n_documents"] == 4 and summary["synthesis"]["n_final"] > 0


def test_training_requires_synthesis(client):
    pid = client.post("/api/projects", json={"name": "x"}).json()["id"]
    assert client.post(f"/api/projects/{pid}/training", json={}).status_code == 400


def test_settings_roundtrip(client):
    s = client.get("/api/settings").json()
    assert s["executive"]["provider"] == "ollama"
    s["executive"]["model"] = "other:7b"
    assert client.put("/api/settings", json=s).json()["executive"]["model"] == "other:7b"
    assert client.get("/api/meta").json()["methods"]["memo"]
