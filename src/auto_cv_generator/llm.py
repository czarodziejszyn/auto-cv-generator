"""Chat model factory. Provider-agnostic via LangChain's `init_chat_model`.

Configure with environment variables (a `.env` file in the project root is loaded):
    CV_MODEL   "<provider>:<model>", default: Gemini Flash (free tier)
    CV_RPM     client-side request limit per minute, default 8 (stays under free-tier quotas)
    + the provider's API key, e.g. GOOGLE_API_KEY, GROQ_API_KEY, OPENAI_API_KEY
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

# Alias that always points at the current Flash model, so model retirements don't break us.
DEFAULT_MODEL = "google_genai:gemini-flash-latest"

_KEY_HINTS = {
    "google_genai": ("GOOGLE_API_KEY", "https://aistudio.google.com/apikey"),
    "groq": ("GROQ_API_KEY", "https://console.groq.com/keys"),
    "openai": ("OPENAI_API_KEY", "https://platform.openai.com/api-keys"),
    "anthropic": ("ANTHROPIC_API_KEY", "https://console.anthropic.com/settings/keys"),
}


class LLMConfigError(Exception):
    pass


def model_spec() -> str:
    load_dotenv()
    return os.environ.get("CV_MODEL", DEFAULT_MODEL)


def get_chat_model(spec: str | None = None, temperature: float = 0.2) -> BaseChatModel:
    spec = spec or model_spec()
    provider = spec.split(":", 1)[0] if ":" in spec else None

    if provider in _KEY_HINTS:
        env_var, url = _KEY_HINTS[provider]
        if not os.environ.get(env_var):
            raise LLMConfigError(f"{env_var} is not set. Get a key at {url} and put it in .env")

    rpm = float(os.environ.get("CV_RPM", "8"))
    limiter = InMemoryRateLimiter(requests_per_second=rpm / 60, check_every_n_seconds=0.1)
    try:
        return init_chat_model(spec, temperature=temperature, rate_limiter=limiter, max_retries=3)
    except ImportError as exc:  # provider package not installed
        raise LLMConfigError(
            f"{exc}. Install the provider package, e.g. `uv add {exc.name}`"
        ) from exc
    except ValueError as exc:
        raise LLMConfigError(f"Invalid CV_MODEL '{spec}': {exc}") from exc
