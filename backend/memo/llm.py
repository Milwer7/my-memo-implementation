"""Thin async client over OpenAI-compatible endpoints, with JSON helpers.

Every model in MeMo (Generator, Executive, Memory, Judge) is accessed only via
its chat interface, which is what makes the Executive a black box (paper Sec. 3).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from openai import AsyncOpenAI

from .config import EndpointConfig

log = logging.getLogger(__name__)


class ChatModel(Protocol):
    """Minimal interface used throughout the code base (easy to fake in tests)."""

    name: str

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str: ...


@dataclass
class UsageStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    errors: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(
            calls=self.calls,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            errors=self.errors,
        )


@dataclass
class OpenAIChatModel:
    cfg: EndpointConfig
    retries: int = 3
    usage: UsageStats = field(default_factory=UsageStats)

    def __post_init__(self) -> None:
        self.name = self.cfg.model
        self._client = AsyncOpenAI(base_url=self.cfg.base_url, api_key=self.cfg.api_key, timeout=self.cfg.timeout_s)
        self._sem = asyncio.Semaphore(self.cfg.max_concurrency)

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        kwargs: dict[str, Any] = dict(
            model=self.cfg.model, messages=messages, temperature=temperature, max_tokens=max_tokens
        )
        if json_mode and self.cfg.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                async with self._sem:
                    resp = await self._client.chat.completions.create(**kwargs)
                self.usage.calls += 1
                if resp.usage:
                    self.usage.prompt_tokens += resp.usage.prompt_tokens or 0
                    self.usage.completion_tokens += resp.usage.completion_tokens or 0
                return resp.choices[0].message.content or ""
            except Exception as exc:  # network errors, 5xx, context overflow...
                last_exc = exc
                self.usage.errors += 1
                log.warning("LLM call to %s failed (attempt %d): %s", self.cfg.model, attempt + 1, exc)
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM call to {self.cfg.model} failed: {last_exc}") from last_exc


@dataclass
class OllamaChatModel:
    """Ollama native /api/chat client (supports num_ctx, think and format=json per request)."""

    cfg: EndpointConfig
    retries: int = 3
    usage: UsageStats = field(default_factory=UsageStats)

    def __post_init__(self) -> None:
        self.name = self.cfg.model
        self._client = httpx.AsyncClient(
            base_url=self.cfg.base_url.rstrip("/").removesuffix("/v1"), timeout=self.cfg.timeout_s
        )
        self._sem = asyncio.Semaphore(self.cfg.max_concurrency)

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "think": self.cfg.think,
            "keep_alive": self.cfg.keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.cfg.num_ctx,
            },
        }
        if json_mode and self.cfg.json_mode:
            body["format"] = "json"
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                async with self._sem:
                    resp = await self._client.post("/api/chat", json=body)
                if resp.status_code == 400 and "think" in resp.text:
                    body.pop("think", None)  # model without thinking support
                    continue
                resp.raise_for_status()
                data = resp.json()
                self.usage.calls += 1
                self.usage.prompt_tokens += data.get("prompt_eval_count", 0) or 0
                self.usage.completion_tokens += data.get("eval_count", 0) or 0
                return (data.get("message") or {}).get("content", "")
            except Exception as exc:
                last_exc = exc
                self.usage.errors += 1
                log.warning("Ollama call to %s failed (attempt %d): %s", self.cfg.model, attempt + 1, exc)
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Ollama call to {self.cfg.model} failed: {last_exc}") from last_exc


def make_model(cfg: EndpointConfig) -> ChatModel:
    return OllamaChatModel(cfg) if cfg.provider == "ollama" else OpenAIChatModel(cfg)


async def unload_ollama(cfg: EndpointConfig) -> bool:
    """Ask Ollama to evict a model from VRAM (frees the GPU before Memory-model training)."""
    if cfg.provider != "ollama":
        return False
    base = cfg.base_url.rstrip("/").removesuffix("/v1")
    try:
        async with httpx.AsyncClient(base_url=base, timeout=30) as c:
            r = await c.post("/api/generate", json={"model": cfg.model, "keep_alive": 0})
            return r.status_code == 200
    except httpx.HTTPError:
        return False


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json(text: str) -> Any:
    """Parse a JSON object out of an LLM reply (tolerates fences, prose, think-tags)."""
    text = _THINK_RE.sub("", text).strip()
    candidates = [text]
    candidates += [m.strip() for m in _FENCE_RE.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for c in candidates:
        try:
            return json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
    # last resort: strip trailing commas
    if start != -1 and end > start:
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", text[start : end + 1]))
        except (json.JSONDecodeError, ValueError):
            pass
    raise ValueError(f"Could not parse JSON from model output: {text[:300]!r}")


async def chat_json(
    model: ChatModel,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    retries: int = 2,
    default: Any = None,
) -> Any:
    """Chat and parse JSON, re-asking on parse failure. Returns ``default`` if all fail."""
    for _ in range(retries + 1):
        try:
            raw = await model.chat(messages, temperature=temperature, max_tokens=max_tokens, json_mode=True)
            return parse_json(raw)
        except ValueError as exc:
            log.debug("JSON parse failed: %s", exc)
            temperature = max(temperature, 0.3)  # nudge away from the same bad sample
    if default is not None:
        return default
    raise ValueError("Model did not return valid JSON")


def build_models(settings) -> dict[str, ChatModel]:
    """Instantiate the four roles. Identical endpoints share a client (and its semaphore),
    so e.g. Generator/Executive/Judge on the same Ollama model share one concurrency limit."""
    cache: dict[tuple, ChatModel] = {}
    out: dict[str, ChatModel] = {}
    for role in ("generator", "executive", "memory", "judge"):
        cfg: EndpointConfig = getattr(settings, role)
        key = (cfg.provider, cfg.base_url, cfg.model, cfg.api_key)
        if key not in cache:
            cache[key] = make_model(cfg)
        out[role] = cache[key]
    return out


async def check_endpoint(cfg: EndpointConfig) -> dict[str, Any]:
    try:
        if cfg.provider == "ollama":
            base = cfg.base_url.rstrip("/").removesuffix("/v1")
            async with httpx.AsyncClient(base_url=base, timeout=5.0) as c:
                r = await c.get("/api/tags")
                r.raise_for_status()
                ids = [m["name"] for m in r.json().get("models", [])]
        else:
            client = AsyncOpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=5.0)
            ids = [m.id for m in (await client.models.list()).data]
        return {"ok": True, "served_models": ids, "model_available": cfg.model in ids}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
