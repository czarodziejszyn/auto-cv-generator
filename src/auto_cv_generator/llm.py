"""Chat model factory. Provider-agnostic via LangChain's `init_chat_model`.

Configure with environment variables (a `.env` file in the working directory is loaded):
    CV_MODEL   comma-separated "<provider>:<model>" list; later models are fallbacks used when
               the earlier ones fail (overloaded, rate-limited). Default: Gemini Flash chain.
    CV_CRITIC_MODEL  chain for the critic. Default: CV_MODEL's chain minus "lite" models, which
               approve everything and would make the review loop meaningless.
    CV_RPM     client-side request limit per minute per model, default 8 (free-tier friendly)
    CV_THINKING  Gemini thinking level: minimal / low / medium / high, default low
               (structured extraction doesn't benefit much from more, and it's ~4x faster)
    CV_CRITIC_THINKING  thinking level for the critic, default medium (subtle problems such as
               misattributed metrics need more reasoning)
    + the provider's API key, e.g. GOOGLE_API_KEY, GROQ_API_KEY, OPENAI_API_KEY
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Literal

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from pydantic import BaseModel

# Most reliable first: the newest Flash on the free tier often answers 503 or hangs until a
# 504 deadline, so it comes late. Free-tier quotas are per model (20 requests/day), so a longer
# chain also means more runs per day.
DEFAULT_MODELS = ",".join(
    f"google_genai:{m}"
    for m in ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite")
)
REQUEST_TIMEOUT_S = 60

_KEY_HINTS = {
    "google_genai": ("GOOGLE_API_KEY", "https://aistudio.google.com/apikey"),
    "groq": ("GROQ_API_KEY", "https://console.groq.com/keys"),
    "openai": ("OPENAI_API_KEY", "https://platform.openai.com/api-keys"),
    "anthropic": ("ANTHROPIC_API_KEY", "https://console.anthropic.com/settings/keys"),
}


class LLMConfigError(Exception):
    pass


Role = Literal["default", "critic"]


def _split(raw: str) -> list[str]:
    return [s.strip() for s in raw.split(",") if s.strip()]


def model_specs(role: Role = "default") -> list[str]:
    load_dotenv(find_dotenv(usecwd=True))
    default = _split(os.environ.get("CV_MODEL") or DEFAULT_MODELS)
    if role == "critic":
        if raw := os.environ.get("CV_CRITIC_MODEL"):
            return _split(raw)
        return [s for s in default if "lite" not in s] or default
    return default


_THINKING = {"default": ("CV_THINKING", "low"), "critic": ("CV_CRITIC_THINKING", "medium")}


def _init(spec: str, role: Role = "default") -> BaseChatModel:
    provider = spec.split(":", 1)[0] if ":" in spec else None
    if provider in _KEY_HINTS:
        env_var, url = _KEY_HINTS[provider]
        if not os.environ.get(env_var):
            raise LLMConfigError(f"{env_var} is not set. Get a key at {url} and put it in .env")

    extra = {}
    if provider == "google_genai":
        env_var, default = _THINKING[role]
        extra["thinking_level"] = os.environ.get(env_var, default)

    rpm = float(os.environ.get("CV_RPM", "8"))
    limiter = InMemoryRateLimiter(requests_per_second=rpm / 60, check_every_n_seconds=0.1)
    try:
        # No retries: overload and daily-quota errors don't recover in seconds, retries only
        # burn quota. The fallback chain handles failures.
        return init_chat_model(
            spec,
            rate_limiter=limiter,
            max_retries=0,
            timeout=REQUEST_TIMEOUT_S,
            **extra,
        )
    except ImportError as exc:  # provider package not installed
        raise LLMConfigError(
            f"{exc}. Install the provider package, e.g. `uv add {exc.name}`"
        ) from exc
    except ValueError as exc:
        raise LLMConfigError(f"Invalid model '{spec}': {exc}") from exc


def get_chat_models(role: Role = "default") -> list[BaseChatModel]:
    """Primary model first, then fallbacks. Sampling uses provider defaults (newer Gemini
    models ignore temperature anyway)."""
    return [_init(spec, role) for spec in model_specs(role)]


def structured[T: BaseModel](models: Sequence[BaseChatModel], schema: type[T]) -> Runnable:
    """`with_structured_output` across the model chain: each model is tried in order."""
    if not models:
        raise LLMConfigError("No chat model configured")
    chain = [m.with_structured_output(schema) for m in models]
    return chain[0].with_fallbacks(chain[1:]) if len(chain) > 1 else chain[0]
