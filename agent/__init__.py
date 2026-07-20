"""Agent layer: the LLM backend (via OpenRouter).

The LLM is used ONLY for judgment (commercial relevance, merging by intent,
naming, buying-power). Everything countable stays deterministic in ``engine/``.
The OpenRouter API key is read here and nowhere else — the frontend never sees it.
"""
