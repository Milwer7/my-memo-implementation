"""Global settings.

Settings come from environment variables (prefix ``MEMO_``, nested with ``__``,
e.g. ``MEMO_EXECUTIVE__MODEL=...``) and can be overridden at runtime from the UI;
runtime overrides are persisted to ``<data_dir>/settings.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

OLLAMA_URL = "http://localhost:11434"
ANTHROPIC_URL = "https://api.anthropic.com"
DEFAULT_BIG = "qwen3.8:27b"  # whatever `ollama list` shows for your model


class EndpointConfig(BaseModel):
    """A chat endpoint.

    provider="ollama": Ollama's native /api/chat (lets us set num_ctx, think, format=json).
    provider="openai": any OpenAI-compatible server (vLLM, llama.cpp, the built-in memory server).
    provider="anthropic": the Claude API. The key is read from ANTHROPIC_API_KEY unless api_key is set.

    ``fallback`` is another endpoint that takes over when this one fails (typically the Claude API
    with a local Ollama model behind it). It is ignored for the Memory role.
    """

    provider: Literal["ollama", "openai", "anthropic"] = "openai"
    base_url: str
    model: str
    api_key: str = "EMPTY"
    max_concurrency: int = 4
    timeout_s: float = 900.0
    json_mode: bool = True
    # Ollama only. Ollama's default context (2-4k) silently truncates long prompts.
    num_ctx: int = 16384
    # Ollama only: disable "thinking" for hybrid reasoning models (faster, cleaner JSON).
    think: bool = False
    keep_alive: str = "30m"
    # Anthropic only: how much the model thinks (thinking tokens count toward max_tokens).
    effort: Literal["low", "medium", "high"] = "low"
    fallback: EndpointConfig | None = None

    @field_validator("fallback", mode="before")
    @classmethod
    def _fallback_defaults(cls, v: object) -> object:
        """A partial fallback (e.g. MEMO_GENERATOR__FALLBACK__MODEL=x) fills in the local Ollama defaults."""
        if isinstance(v, dict):
            return {**_big(4).model_dump(exclude={"fallback"}), **v}
        return v


class RetrievalConfig(BaseModel):
    """Settings for the retrieval baselines (BM25 / dense / perfect retrieval)."""

    top_k: int = 9  # paper: top-k=9 with adaptive backoff
    dense_model: str = "BAAI/bge-base-en-v1.5"  # paper uses NV-Embed-V2 (7B); swap if you like
    dense_device: str = "cpu"  # keep the GPU for the LLMs by default
    executive_context_tokens: int = 16384  # keep <= executive.num_ctx
    reserve_tokens: int = 1536  # room for the prompt scaffolding + answer
    chars_per_token: float = 3.5  # conservative token estimate for backoff


def _big(concurrency: int) -> EndpointConfig:
    return EndpointConfig(provider="ollama", base_url=OLLAMA_URL, model=DEFAULT_BIG, max_concurrency=concurrency)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEMO_", env_nested_delimiter="__", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")

    generator: EndpointConfig = _big(4)
    executive: EndpointConfig = _big(4)
    judge: EndpointConfig = _big(4)
    memory: EndpointConfig = EndpointConfig(
        provider="openai",
        base_url="http://localhost:8001/v1",
        model="memory",
        max_concurrency=32,
        json_mode=False,
    )
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)

    # Python used to launch training / the memory server as subprocesses
    # (the environment with torch + transformers installed).
    python_binary: str = "python"

    @field_validator("generator", "executive", "judge", "memory", "retrieval", mode="before")
    @classmethod
    def _merge_partial(cls, v: object, info: ValidationInfo) -> object:
        """Let e.g. MEMO_EXECUTIVE__MODEL=x override one field instead of the whole section."""
        if isinstance(v, dict):
            field = cls.model_fields[info.field_name]
            default = field.default_factory() if field.default_factory else field.default
            return {**default.model_dump(), **v}
        return v

    @field_validator("memory")
    @classmethod
    def _memory_has_no_fallback(cls, v: EndpointConfig) -> EndpointConfig:
        # The Memory model is the trained checkpoint; another model cannot stand in for it.
        return v.model_copy(update={"fallback": None}) if v.fallback else v

    @property
    def overrides_path(self) -> Path:
        return self.data_dir / "settings.json"


_ENDPOINTS = ("generator", "executive", "memory", "judge")
_EDITABLE = _ENDPOINTS + ("retrieval",)
_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        s = Settings()
        if s.overrides_path.exists():
            s = s.model_copy(update=_parse_overrides(json.loads(s.overrides_path.read_text(encoding="utf-8"))))
        _settings = s
    return _settings


def _parse_overrides(data: dict) -> dict:
    out: dict = {}
    for key in _EDITABLE:
        if key in data:
            if key == "retrieval":
                out[key] = RetrievalConfig(**data[key])
            else:
                section = dict(data[key])
                if key == "memory":
                    section["fallback"] = None
                out[key] = EndpointConfig(**section)
    return out


def update_settings(data: dict) -> Settings:
    """Apply and persist runtime overrides (only the editable sections)."""
    global _settings
    s = get_settings().model_copy(update=_parse_overrides(data))
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.overrides_path.write_text(json.dumps(public_settings(s), indent=2), encoding="utf-8")
    _settings = s
    return s


def set_settings(s: Settings) -> None:
    """Replace the global settings (used by tests)."""
    global _settings
    _settings = s


def public_settings(s: Settings) -> dict:
    return {k: getattr(s, k).model_dump() for k in _EDITABLE}
