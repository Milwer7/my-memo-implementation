"""Thin async clients (Ollama, OpenAI-compatible, Claude API) with fallback and JSON helpers.

Every model in MeMo (Generator, Executive, Memory, Judge) is accessed only via
its chat interface, which is what makes the Executive a black box (paper Sec. 3).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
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


JSON_INSTRUCTION = "Reply with a single valid JSON object only: no prose, no markdown fences."
# Thinking tokens count toward max_tokens on current Claude models, so the small budgets
# sized for local models could end a reply before any text. Never ask for less than this.
ANTHROPIC_MIN_TOKENS = 4096


def anthropic_api_key(cfg: EndpointConfig) -> str | None:
    """An explicit key in the config wins; otherwise the SDK reads ANTHROPIC_API_KEY."""
    return cfg.api_key if cfg.api_key not in ("", "EMPTY") else None


@dataclass
class AnthropicChatModel:
    """The Claude API through the official SDK, which already retries 429/5xx with backoff.

    Current models reject temperature/top_p and assistant prefill, so sampling is left to
    the model and JSON is requested in the system prompt (``parse_json`` is tolerant).
    """

    cfg: EndpointConfig
    retries: int = 2
    usage: UsageStats = field(default_factory=UsageStats)

    def __post_init__(self) -> None:
        import anthropic  # imported lazily: only needed when a role uses the Claude API

        self.name = self.cfg.model
        self._anthropic = anthropic
        self._client = anthropic.AsyncAnthropic(
            api_key=anthropic_api_key(self.cfg),
            base_url=self.cfg.base_url or None,
            timeout=self.cfg.timeout_s,
            max_retries=self.retries,
        )
        self._sem = asyncio.Semaphore(self.cfg.max_concurrency)

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,  # accepted for interface compatibility; not sent
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        if json_mode and self.cfg.json_mode:
            system = f"{system}\n\n{JSON_INSTRUCTION}".strip()
        turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        kwargs: dict[str, Any] = dict(
            model=self.cfg.model,
            max_tokens=max(max_tokens, ANTHROPIC_MIN_TOKENS),
            messages=turns,
            output_config={"effort": self.cfg.effort},
        )
        if system:
            kwargs["system"] = system
        err = self._anthropic
        try:
            async with self._sem:
                resp = await self._client.messages.create(**kwargs)
        except err.AuthenticationError as exc:
            self.usage.errors += 1
            raise RuntimeError("Claude API rejected the key. Set ANTHROPIC_API_KEY.") from exc
        except err.APIStatusError as exc:
            self.usage.errors += 1
            raise RuntimeError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except err.APIConnectionError as exc:  # includes timeouts
            self.usage.errors += 1
            raise RuntimeError(f"Cannot reach the Claude API: {exc}") from exc

        self.usage.calls += 1
        self.usage.prompt_tokens += resp.usage.input_tokens or 0
        self.usage.completion_tokens += resp.usage.output_tokens or 0
        text = "".join(block.text for block in resp.content if block.type == "text")
        if resp.stop_reason == "refusal":
            self.usage.errors += 1
            raise RuntimeError(f"Claude ({self.cfg.model}) declined the request")
        if not text and resp.stop_reason == "max_tokens":
            self.usage.errors += 1
            raise RuntimeError(f"Claude ({self.cfg.model}) hit max_tokens before answering; lower the effort")
        return text


@dataclass
class FallbackUsage:
    """Combined usage of a primary endpoint and its fallback (``calls`` etc. are totals)."""

    primary: UsageStats
    fallback: UsageStats
    fallback_calls: int = 0

    @property
    def calls(self) -> int:
        return self.primary.calls + self.fallback.calls

    def as_dict(self) -> dict[str, Any]:
        total = {k: self.primary.as_dict()[k] + self.fallback.as_dict()[k] for k in self.primary.as_dict()}
        return {
            **total,
            "fallback_calls": self.fallback_calls,
            "primary": self.primary.as_dict(),
            "fallback": self.fallback.as_dict(),
        }


class FallbackChatModel:
    """Try the primary endpoint; when it fails, answer with the fallback instead.

    After ``failure_threshold`` consecutive primary failures the primary is skipped for
    ``cooldown_s`` seconds, so an outage or exhausted quota doesn't add the primary's
    retry latency to every call. Errors from the fallback itself are raised.
    """

    def __init__(
        self,
        primary: ChatModel,
        fallback: ChatModel,
        *,
        failure_threshold: int = 3,
        cooldown_s: float = 120.0,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = primary.name
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._consecutive_failures = 0
        self._skip_until = 0.0
        self._fallback_calls = 0
        self.last_error: str | None = None

    @property
    def usage(self) -> FallbackUsage:
        def stats(m: ChatModel) -> UsageStats:
            u = getattr(m, "usage", None)
            return u if isinstance(u, UsageStats) else UsageStats()

        return FallbackUsage(stats(self.primary), stats(self.fallback), self._fallback_calls)

    def _primary_open(self) -> bool:
        return time.monotonic() >= self._skip_until

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        kwargs = dict(temperature=temperature, max_tokens=max_tokens, json_mode=json_mode)
        if self._primary_open():
            try:
                out = await self.primary.chat(messages, **kwargs)
                self._consecutive_failures = 0
                return out
            except Exception as exc:
                self.last_error = str(exc)
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.failure_threshold:
                    self._skip_until = time.monotonic() + self.cooldown_s
                    log.warning(
                        "%s failed %d times in a row; using %s for the next %.0fs",
                        self.primary.name,
                        self._consecutive_failures,
                        self.fallback.name,
                        self.cooldown_s,
                    )
                else:
                    log.warning("%s failed, falling back to %s: %s", self.primary.name, self.fallback.name, exc)
        self._fallback_calls += 1
        return await self.fallback.chat(messages, **kwargs)


def _make_base(cfg: EndpointConfig) -> ChatModel:
    if cfg.provider == "ollama":
        return OllamaChatModel(cfg)
    if cfg.provider == "anthropic":
        return AnthropicChatModel(cfg)
    return OpenAIChatModel(cfg)


def _key(cfg: EndpointConfig) -> tuple:
    return (cfg.provider, cfg.base_url, cfg.model, cfg.api_key)


def make_model(cfg: EndpointConfig, cache: dict[tuple, ChatModel] | None = None) -> ChatModel:
    """Build the client for an endpoint, wrapped with its fallback if it has one.

    ``cache`` shares base clients (and their concurrency limits) between roles, so a
    local fallback and a role that uses the same Ollama model directly share one limit.
    """
    cache = {} if cache is None else cache

    def base(c: EndpointConfig) -> ChatModel:
        if _key(c) not in cache:
            cache[_key(c)] = _make_base(c)
        return cache[_key(c)]

    if cfg.fallback is None:
        return base(cfg)
    wkey = ("fallback", _key(cfg), _key(cfg.fallback))
    if wkey not in cache:
        cache[wkey] = FallbackChatModel(base(cfg), base(cfg.fallback))
    return cache[wkey]


def endpoint_chain(cfg: EndpointConfig) -> list[EndpointConfig]:
    """The endpoint followed by its fallback, if any."""
    return [cfg] + ([cfg.fallback] if cfg.fallback else [])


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
    return {role: make_model(getattr(settings, role), cache) for role in ("generator", "executive", "memory", "judge")}


async def check_endpoint(cfg: EndpointConfig) -> dict[str, Any]:
    out = await _check_one(cfg)
    if cfg.fallback:
        out["fallback"] = await _check_one(cfg.fallback)
    return out


async def _check_one(cfg: EndpointConfig) -> dict[str, Any]:
    try:
        if cfg.provider == "anthropic":
            import anthropic

            client = anthropic.AsyncAnthropic(
                api_key=anthropic_api_key(cfg), base_url=cfg.base_url or None, timeout=5.0, max_retries=0
            )
            ids = [m.id async for m in client.models.list()]
        elif cfg.provider == "ollama":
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
