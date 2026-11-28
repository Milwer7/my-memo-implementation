"""Chat models for every MeMo role, built on LangChain, plus JSON helpers.

Every model in MeMo (Generator, Executive, Memory, Judge) is accessed only via
its chat interface, which is what makes the Executive a black box (paper Sec. 3).
Each endpoint is a LangChain chat model (ChatOllama, ChatOpenAI or ChatAnthropic)
behind the small ``ChatModel`` interface the pipeline uses, and a fallback endpoint
is wired in with ``Runnable.with_fallbacks``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda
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


JSON_INSTRUCTION = "Reply with a single valid JSON object only: no prose, no markdown fences."
# Thinking tokens count toward max_tokens on current Claude models, so the small budgets
# sized for local models could end a reply before any text. Never ask for less than this.
ANTHROPIC_MIN_TOKENS = 4096


def anthropic_api_key(cfg: EndpointConfig) -> str | None:
    """An explicit key in the config wins; otherwise the SDK reads ANTHROPIC_API_KEY."""
    return cfg.api_key if cfg.api_key not in ("", "EMPTY") else None


def ollama_host(cfg: EndpointConfig) -> str:
    return cfg.base_url.rstrip("/").removesuffix("/v1")


def build_chat_model(cfg: EndpointConfig, retries: int = 2, **extra: Any) -> BaseChatModel:
    """The LangChain chat model for an endpoint. Per-call settings are bound in ``LangChainChatModel``.

    ``extra`` goes to the model's constructor (e.g. a custom HTTP client in tests).
    """
    if cfg.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=cfg.model,
            base_url=ollama_host(cfg),
            num_ctx=cfg.num_ctx,
            keep_alive=cfg.keep_alive,
            client_kwargs={"timeout": cfg.timeout_s},
            **extra,
        )
    if cfg.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=cfg.model,
            api_key=anthropic_api_key(cfg),
            base_url=cfg.base_url or None,
            reasoning_effort=cfg.effort,
            max_retries=retries,  # the SDK retries 429/5xx and honours retry-after
            timeout=cfg.timeout_s,
            **extra,
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=cfg.model,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        max_retries=retries,
        timeout=cfg.timeout_s,
        **extra,
    )


class LangChainChatModel:
    """One endpoint served through a LangChain chat model.

    Adds what the pipeline needs on top of LangChain: a concurrency limit shared by every
    role that uses this endpoint, usage counters, and provider-specific per-call settings.

    - Ollama: ``num_ctx``, ``think`` and ``format="json"`` are sent on every request (Ollama's
      default 2-4k context would silently truncate the synthesis prompts).
    - Claude: current models reject ``temperature`` and assistant prefill, so neither is sent;
      JSON is requested in the system prompt and ``max_tokens`` is at least 4096.
    - OpenAI-compatible: ``response_format={"type": "json_object"}`` in JSON mode.
    """

    def __init__(self, cfg: EndpointConfig, llm: BaseChatModel | None = None, retries: int = 3) -> None:
        self.cfg = cfg
        self.name = cfg.model
        self.llm = llm or build_chat_model(cfg)
        self.retries = retries
        self.usage = UsageStats()
        self._sem = asyncio.Semaphore(cfg.max_concurrency)
        self._think: bool | None = cfg.think

    def _bound(self, *, temperature: float, max_tokens: int, json_mode: bool) -> Runnable:
        json_on = json_mode and self.cfg.json_mode
        if self.cfg.provider == "ollama":
            import ollama

            bound = self.llm.bind(
                stream=False,
                reasoning=self._think,
                format="json" if json_on else None,
                options={"num_ctx": self.cfg.num_ctx, "num_predict": max_tokens, "temperature": temperature},
            )
            # Local server: retry transient failures here (the cloud SDKs retry on their own).
            return bound.with_retry(
                stop_after_attempt=self.retries,
                retry_if_exception_type=(httpx.HTTPError, ConnectionError, ollama.ResponseError),
            )
        if self.cfg.provider == "anthropic":
            return self.llm.bind(max_tokens=max(max_tokens, ANTHROPIC_MIN_TOKENS))
        kwargs: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
        if json_on:
            kwargs["response_format"] = {"type": "json_object"}
        return self.llm.bind(**kwargs)

    def _messages(self, messages: list[dict[str, str]], json_mode: bool) -> list[dict[str, str]]:
        if self.cfg.provider != "anthropic" or not (json_mode and self.cfg.json_mode):
            return messages
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [m for m in messages if m["role"] != "system"]
        return [{"role": "system", "content": f"{system}\n\n{JSON_INSTRUCTION}".strip()}, *rest]

    async def _invoke(self, messages: list[dict[str, str]], **params: Any) -> AIMessage:
        msgs = self._messages(messages, params["json_mode"])
        async with self._sem:
            try:
                return await self._bound(**params).ainvoke(msgs)
            except Exception as exc:
                # Hybrid-reasoning flag on a model without thinking support: drop it and retry once.
                if self.cfg.provider == "ollama" and self._think is not None and "think" in str(exc).lower():
                    self._think = None
                    return await self._bound(**params).ainvoke(msgs)
                raise

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        try:
            msg = await self._invoke(messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode)
        except Exception as exc:  # network errors, 5xx, context overflow, bad key...
            self.usage.errors += 1
            log.warning("%s call to %s failed: %s", self.cfg.provider, self.cfg.model, exc)
            raise RuntimeError(f"{self.cfg.provider} call to {self.cfg.model} failed: {_describe(exc)}") from exc

        self.usage.calls += 1
        if msg.usage_metadata:
            self.usage.prompt_tokens += msg.usage_metadata.get("input_tokens", 0) or 0
            self.usage.completion_tokens += msg.usage_metadata.get("output_tokens", 0) or 0
        text = msg.text  # text blocks only; thinking blocks are dropped
        stop = msg.response_metadata.get("stop_reason")
        if stop == "refusal":
            self.usage.errors += 1
            raise RuntimeError(f"{self.cfg.model} declined the request")
        if not text and stop == "max_tokens":
            self.usage.errors += 1
            raise RuntimeError(f"{self.cfg.model} hit max_tokens before answering; lower the effort")
        return text


def _describe(exc: Exception) -> str:
    try:
        import anthropic

        if isinstance(exc, anthropic.AuthenticationError):
            return "the Claude API rejected the key; set ANTHROPIC_API_KEY"
    except ImportError:
        pass
    return str(exc)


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


class PrimaryCoolingDown(RuntimeError):
    """Raised instead of calling a primary that is being skipped, so the fallback runs at once."""


class FallbackChatModel:
    """``primary.with_fallbacks([fallback])``, with a cooldown LangChain doesn't provide.

    After ``failure_threshold`` consecutive primary failures the primary is skipped for
    ``cooldown_s`` seconds, so an outage or exhausted quota doesn't add the primary's
    retry latency to every call.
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

    def _runnable(self, kwargs: dict[str, Any]) -> Runnable:
        async def primary(messages: list[dict[str, str]]) -> str:
            if time.monotonic() < self._skip_until:
                raise PrimaryCoolingDown(f"{self.primary.name} is cooling down")
            try:
                out = await self.primary.chat(messages, **kwargs)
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
                raise
            self._consecutive_failures = 0
            return out

        async def fallback(messages: list[dict[str, str]]) -> str:
            self._fallback_calls += 1
            return await self.fallback.chat(messages, **kwargs)

        return RunnableLambda(primary, name=self.primary.name).with_fallbacks(
            [RunnableLambda(fallback, name=self.fallback.name)]
        )

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        kwargs = dict(temperature=temperature, max_tokens=max_tokens, json_mode=json_mode)
        try:
            return await self._runnable(kwargs).ainvoke(messages)
        except Exception as exc:
            # with_fallbacks re-raises the primary's error; say that both endpoints failed.
            raise RuntimeError(
                f"{self.primary.name} and its fallback {self.fallback.name} both failed "
                f"(primary: {self.last_error or exc})"
            ) from exc


def _make_base(cfg: EndpointConfig) -> ChatModel:
    return LangChainChatModel(cfg)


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
    try:
        async with httpx.AsyncClient(base_url=ollama_host(cfg), timeout=30) as c:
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
            async with httpx.AsyncClient(base_url=ollama_host(cfg), timeout=5.0) as c:
                r = await c.get("/api/tags")
                r.raise_for_status()
                ids = [m["name"] for m in r.json().get("models", [])]
        else:
            client = AsyncOpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=5.0)
            ids = [m.id for m in (await client.models.list()).data]
        return {"ok": True, "served_models": ids, "model_available": cfg.model in ids}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
