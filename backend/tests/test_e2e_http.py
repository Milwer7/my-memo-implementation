"""End to end over real HTTP: every role goes through the LangChain clients to a local fake server.

The server speaks the OpenAI chat-completions protocol and answers with ``FakeLLM``, so this
exercises request building, JSON mode, usage parsing and fallbacks without any real model.
"""

import asyncio
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from memo import config
from memo.api import main as api
from memo.config import EndpointConfig

from . import test_api
from .fakes import FakeLLM


def fake_openai_server() -> FastAPI:
    app = FastAPI()
    llm = FakeLLM()
    app.state.requests = []

    @app.post("/v1/chat/completions")
    async def chat(body: dict) -> dict:
        app.state.requests.append(body)
        text = await llm.chat(body["messages"])
        return {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    return app


@pytest.fixture
def server():
    app = fake_openai_server()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=lambda: asyncio.run(srv.serve()), daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.01)
    port = srv.servers[0].sockets[0].getsockname()[1]
    yield app, f"http://127.0.0.1:{port}/v1"
    srv.should_exit = True
    thread.join(timeout=5)


def make_client(tmp_path, **roles):
    config.set_settings(config.Settings(data_dir=tmp_path, **roles))
    return TestClient(api.app)


def test_full_flow_over_http(tmp_path, server):
    app, url = server
    ep = EndpointConfig(provider="openai", base_url=url, model="fake")
    memory = ep.model_copy(update={"json_mode": False})
    with make_client(tmp_path, generator=ep, executive=ep, judge=ep, memory=memory) as client:
        test_api.test_full_flow(client)  # the same flow as the in-process API test
    config.set_settings(None)

    json_requests = [r for r in app.state.requests if "response_format" in r]
    assert json_requests and all(r["response_format"] == {"type": "json_object"} for r in json_requests)
    assert all("max_completion_tokens" in r for r in app.state.requests)
    # Memory-model calls are plain text (json_mode off on that endpoint)
    memory_calls = [r for r in app.state.requests if r["messages"][0]["content"].startswith("You are a memory model")]
    assert memory_calls and all("response_format" not in r for r in memory_calls)


def test_dead_claude_api_falls_back_to_local(tmp_path, server):
    _, url = server
    local = EndpointConfig(provider="openai", base_url=url, model="fake")
    dead_claude = EndpointConfig(
        provider="anthropic",
        base_url="http://127.0.0.1:1",  # nothing listens here
        model="claude-haiku-5-5",
        api_key="test",
        timeout_s=2,
        fallback=local,
    )
    memory = local.model_copy(update={"json_mode": False})
    with make_client(tmp_path, generator=local, executive=dead_claude, judge=local, memory=memory) as client:
        pid = client.post("/api/projects", json={"name": "fb"}).json()["id"]
        docs = b'{"id": "d1", "title": "Eiffel Tower", "text": "The Eiffel Tower is in Paris."}'
        client.post(f"/api/projects/{pid}/documents", files=[("files", ("c.jsonl", docs, "application/json"))])
        evalset = b'{"id": "q1", "question": "What is the capital of France?", "answers": ["Paris"]}'
        client.post(f"/api/projects/{pid}/eval-set", files={"file": ("e.jsonl", evalset)})

        job = client.post(f"/api/projects/{pid}/evaluations", json={"methods": ["no_context"], "n_runs": 1}).json()
        job = test_api.wait_job(client, job["id"], timeout=60)
        assert job["status"] == "completed", job
        result = job["result"]
        assert result["fallback_usage"]["executive"]["fallback_calls"] >= 1

        ev = client.get(f"/api/projects/{pid}/evaluations/{result['id']}").json()
        assert ev["fallback_models"] == {"executive": "fake"}
        assert ev["fallback_usage"]["executive"]["primary"]["errors"] >= 1
        assert ev["results"][0]["error"] is None  # the answer came from the fallback
    config.set_settings(None)
