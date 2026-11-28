import json

import httpx2 as httpx  # the anthropic SDK ships its own httpx fork
import pytest

from memo.config import EndpointConfig, Settings, update_settings
from memo.llm import (
    ANTHROPIC_MIN_TOKENS,
    JSON_INSTRUCTION,
    FallbackChatModel,
    LangChainChatModel,
    UsageStats,
    build_chat_model,
    build_models,
    chat_json,
)

MESSAGES = [{"role": "system", "content": "You are a judge."}, {"role": "user", "content": "Is it right?"}]


class ScriptedModel:
    """Returns its reply, or raises while ``fail`` is true."""

    def __init__(self, name: str, reply: str = '{"ok": true}', fail: bool = False):
        self.name = name
        self.reply = reply
        self.fail = fail
        self.calls = 0
        self.usage = UsageStats()

    async def chat(self, messages, *, temperature=0.0, max_tokens=1024, json_mode=False) -> str:
        self.calls += 1
        if self.fail:
            self.usage.errors += 1
            raise RuntimeError(f"{self.name} is down")
        self.usage.calls += 1
        return self.reply


def anthropic_model(handler, **cfg) -> LangChainChatModel:
    """A ChatAnthropic-backed endpoint whose HTTP traffic goes to ``handler``."""
    ep = EndpointConfig(
        provider="anthropic", base_url="https://api.anthropic.com", model="claude-haiku-5-5", api_key="test", **cfg
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LangChainChatModel(ep, llm=build_chat_model(ep, retries=0, http_async_client=client))


def message(text: str, stop_reason: str = "end_turn") -> dict:
    content = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    if text:
        content.append({"type": "text", "text": text})
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }


async def test_anthropic_request_shape_and_reply():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=message('{"verdict": "yes"}'))

    m = anthropic_model(handler, effort="medium")
    r = await chat_json(m, MESSAGES, temperature=0.3, max_tokens=512)

    assert r == {"verdict": "yes"}
    assert seen["system"] == f"You are a judge.\n\n{JSON_INSTRUCTION}"
    assert seen["messages"] == [{"role": "user", "content": "Is it right?"}]
    assert "temperature" not in seen  # rejected by current Claude models
    assert seen["max_tokens"] == ANTHROPIC_MIN_TOKENS
    assert seen["output_config"] == {"effort": "medium"}
    assert m.usage.calls == 1 and m.usage.prompt_tokens == 11 and m.usage.completion_tokens == 7


@pytest.mark.parametrize(
    ("status", "body", "match"),
    [
        (200, message("", stop_reason="refusal"), "declined"),
        (200, message("", stop_reason="max_tokens"), "max_tokens"),
        (401, {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}, "ANTHROPIC_API_KEY"),
        (429, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}, "429"),
    ],
)
async def test_anthropic_failures_raise(status, body, match):
    m = anthropic_model(lambda request: httpx.Response(status, json=body))
    with pytest.raises(RuntimeError, match=match):
        await m.chat(MESSAGES)
    assert m.usage.errors == 1


async def test_fallback_answers_when_primary_fails():
    primary, local = ScriptedModel("claude", fail=True), ScriptedModel("qwen", reply='{"from": "local"}')
    m = FallbackChatModel(primary, local)

    assert await chat_json(m, MESSAGES) == {"from": "local"}
    usage = m.usage.as_dict()
    assert usage["fallback_calls"] == 1 and usage["calls"] == 1
    assert usage["primary"]["errors"] == 1 and m.last_error == "claude is down"

    primary.fail = False  # recovered: the primary is used again
    assert await m.chat(MESSAGES) == '{"ok": true}'
    assert m.usage.as_dict()["fallback_calls"] == 1


async def test_fallback_skips_primary_during_cooldown():
    primary, local = ScriptedModel("claude", fail=True), ScriptedModel("qwen")
    m = FallbackChatModel(primary, local, failure_threshold=2, cooldown_s=60)

    for _ in range(5):
        await m.chat(MESSAGES)
    assert primary.calls == 2  # after two straight failures it stops paying for the primary
    assert local.calls == 5


async def test_fallback_errors_propagate():
    m = FallbackChatModel(ScriptedModel("claude", fail=True), ScriptedModel("qwen", fail=True))
    with pytest.raises(RuntimeError, match="claude and its fallback qwen both failed"):
        await m.chat(MESSAGES)


def test_build_models_wraps_and_shares_local_client():
    local = EndpointConfig(provider="ollama", base_url="http://localhost:11434", model="qwen3.8:27b")
    claude = EndpointConfig(
        provider="anthropic", base_url="https://api.anthropic.com", model="claude-haiku-5-5", fallback=local
    )
    s = Settings(generator=claude, executive=claude, judge=local)
    models = build_models(s)

    assert isinstance(models["generator"], FallbackChatModel)
    assert type(models["generator"].primary.llm).__name__ == "ChatAnthropic"
    assert type(models["judge"].llm).__name__ == "ChatOllama"
    assert models["generator"] is models["executive"]
    # the judge and the fallback use the same Ollama model, so they share one client and concurrency limit
    assert models["generator"].fallback is models["judge"]


def test_fallback_from_env_fills_local_defaults(monkeypatch):
    monkeypatch.setenv("MEMO_GENERATOR__PROVIDER", "anthropic")
    monkeypatch.setenv("MEMO_GENERATOR__BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("MEMO_GENERATOR__MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("MEMO_GENERATOR__FALLBACK__MODEL", "qwen3:8b")
    s = Settings()
    fb = s.generator.fallback
    assert s.generator.provider == "anthropic"
    assert fb is not None and fb.provider == "ollama" and fb.model == "qwen3:8b"
    assert fb.base_url == "http://localhost:11434"


def test_memory_never_gets_a_fallback(tmp_path, monkeypatch):
    from memo import config

    local = {"provider": "ollama", "base_url": "http://localhost:11434", "model": "qwen3:8b"}
    s = Settings(data_dir=tmp_path, memory={"fallback": local})
    assert s.memory.fallback is None

    monkeypatch.setattr(config, "_settings", s)
    saved = update_settings({"memory": {**s.memory.model_dump(), "fallback": local}})
    assert saved.memory.fallback is None


async def test_openai_compatible_request_shape():
    """The Memory model and vLLM go through ChatOpenAI; the memory server reads these fields."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "memory",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            },
        )

    ep = EndpointConfig(provider="openai", base_url="http://localhost:8001/v1", model="memory", json_mode=False)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    m = LangChainChatModel(ep, llm=build_chat_model(ep, retries=0, http_async_client=client))

    assert await m.chat(MESSAGES, temperature=0.1, max_tokens=128, json_mode=True) == "Paris"
    assert seen["temperature"] == 0.1 and seen["max_completion_tokens"] == 128
    assert "response_format" not in seen  # json_mode is off for this endpoint
    assert m.usage.prompt_tokens == 4
