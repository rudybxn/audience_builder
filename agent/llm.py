"""LangChain client factory — OpenRouter (OpenAI-compatible).

All LLM calls in the project go through OpenRouter. We use ``langchain_openai``
pointed at OpenRouter's base URL, so any OpenRouter model slug works and the
provider is swappable via config alone.

Structured output uses ``.with_structured_output(Schema, method="function_calling")``,
which is broadly supported across OpenRouter-hosted models (Claude, GPT, Gemini).

The API key lives only in this layer (read from config). The frontend never
imports this module.
"""

from __future__ import annotations

from typing import Optional, Type

from pydantic import BaseModel

from config import Settings, get_settings

# Module-level cache keyed by the hashable config fields that define a client.
# (Settings itself is a pydantic model and not hashable, so we can't lru_cache on it.)
_LLM_CACHE: dict = {}


def get_llm(settings: Optional[Settings] = None):
    """Return a (cached) LangChain chat model bound to OpenRouter.

    Raises a clear error if the key is missing, since every LLM step depends on it.
    """
    settings = settings or get_settings()
    key = (settings.llm_model, settings.llm_base_url, settings.llm_temperature,
           settings.openrouter_api_key)
    if key in _LLM_CACHE:
        return _LLM_CACHE[key]
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to your .env "
            "(get one at https://openrouter.ai/keys)."
        )

    # Imported here so the engine layer can be used without langchain installed.
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        # OpenRouter attribution headers (used for their ranking; harmless).
        default_headers={
            "HTTP-Referer": settings.openrouter_referer,
            "X-Title": settings.openrouter_title,
        },
        max_retries=2,
        timeout=settings.request_timeout,
    )
    _LLM_CACHE[key] = llm
    return llm


def structured(schema: Type[BaseModel], settings: Optional[Settings] = None):
    """Return an LLM that emits validated instances of ``schema``.

    Uses function-calling so the model is forced into the Pydantic shape.
    """
    llm = get_llm(settings)
    return llm.with_structured_output(schema, method="function_calling")
