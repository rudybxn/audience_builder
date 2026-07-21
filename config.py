"""Central configuration, loaded from environment / .env via pydantic-settings.

Everything tunable lives here so the pipeline can be reproduced and re-tuned
without touching code. See CLAUDE.md §11 for the contract.

The LLM key is read here but is only ever *used* inside the ``agent/`` layer.
The frontend talks to the backend over HTTP and never imports this with a key.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root — used to anchor the on-disk cache regardless of CWD.
ROOT_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Runtime settings. Values come from env vars / a local ``.env`` file."""

    model_config = SettingsConfigDict(
        # Anchor to the repo root so the .env is found no matter where the app is
        # launched from (uvicorn/streamlit CWD varies). Also honor a plain "./.env".
        env_file=(str(ROOT_DIR / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- LLM (server-side only) -------------------------------------------
    # All LLM calls go through OpenRouter (OpenAI-compatible API). The key is
    # read here and used only in agent/; the frontend never sees it.
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    # OpenRouter's OpenAI-compatible base URL. Swap for another OpenAI-compatible
    # gateway if needed.
    llm_base_url: str = Field(default="https://openrouter.ai/api/v1", alias="LLM_BASE_URL")
    # OpenRouter model slug — provider/model. Default is a small, cheap model.
    # Any OpenRouter slug works (e.g. openai/gpt-4o-mini, google/gemini-flash-1.5).
    llm_model: str = Field(default="anthropic/claude-haiku-4.5", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    # Optional attribution headers OpenRouter uses for ranking (harmless if unset).
    openrouter_referer: str = Field(
        default="https://github.com/example/audience-trend-miner", alias="OPENROUTER_REFERER"
    )
    openrouter_title: str = Field(default="Audience Trend Miner", alias="OPENROUTER_TITLE")
    # Batch size for the (batched) commercial-relevance classifier.
    llm_batch_size: int = Field(default=25, alias="LLM_BATCH_SIZE")

    # ---- Wikimedia data source --------------------------------------------
    # MANDATORY per the API's etiquette rules. Must identify you + contact.
    wikimedia_user_agent: str = Field(
        default=(
            "AudienceTrendMiner/1.0 "
            "(https://github.com/example/audience-trend-miner; you@example.com)"
        ),
        alias="WIKIMEDIA_USER_AGENT",
    )
    wikimedia_project: str = Field(default="en.wikipedia.org", alias="WIKIMEDIA_PROJECT")
    # Default = THIS WEEK: the latest week that already has data, i.e.
    # "today - CLOSING_LAG_DAYS" (the API lags ~1-2 days). Leave TARGET_WEEK_END
    # UNSET for a live "this week" run; set it only to PIN a reproducible demo
    # week (spec §12). The dashboard's week picker overrides this per request.
    target_week_end: Optional[str] = Field(default=None, alias="TARGET_WEEK_END")
    closing_lag_days: int = Field(default=2, alias="CLOSING_LAG_DAYS")

    # ---- Trending heuristic knobs (§5) ------------------------------------
    v_floor: int = Field(default=50_000, alias="V_FLOOR")          # absolute weekly-view floor
    r_min: float = Field(default=2.5, alias="R_MIN")               # spike ratio gate (2.0-3.0)
    baseline_weeks: int = Field(default=4, alias="BASELINE_WEEKS")
    baseline_floor: int = Field(default=1_000, alias="BASELINE_FLOOR")  # denominator floor
    # Weekly views below which a page is treated as (near-)zero history -> net-new.
    net_new_baseline_max: int = Field(default=500, alias="NET_NEW_BASELINE_MAX")
    top_n_candidates: int = Field(default=80, alias="TOP_N_CANDIDATES")
    # Perf cap: max per-article baseline network calls per run. Only the top-N
    # volume-gate survivors (by weekly views) get a baseline fetch, so a cold week
    # is bounded instead of making one throttled call per gated survivor. Keep it
    # comfortably above TOP_N_CANDIDATES.
    baseline_fetch_cap: int = Field(default=200, alias="BASELINE_FETCH_CAP")

    # ---- Clustering knobs (§6) --------------------------------------------
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL"
    )
    distance_threshold: float = Field(default=0.55, alias="DISTANCE_THRESHOLD")  # cut the dendrogram
    min_cluster_size: int = Field(default=2, alias="MIN_CLUSTER_SIZE")           # drop singletons/tiny

    # ---- Merge loop guards (§8a) ------------------------------------------
    merge_max_iters: int = Field(default=20, alias="MERGE_MAX_ITERS")
    merge_min_groups: int = Field(default=3, alias="MERGE_MIN_GROUPS")  # never collapse below this

    # ---- Infra -------------------------------------------------------------
    cache_dir: Path = Field(default=ROOT_DIR / ".cache", alias="CACHE_DIR")
    request_timeout: float = Field(default=30.0, alias="REQUEST_TIMEOUT")
    # Politeness throttle + backoff for the Wikimedia API (blocks clients that strain it).
    request_min_interval: float = Field(default=0.35, alias="REQUEST_MIN_INTERVAL")
    request_max_retries: int = Field(default=4, alias="REQUEST_MAX_RETRIES")
    # Where the frontend reaches the backend. Never carries a key.
    api_url: str = Field(default="http://127.0.0.1:8000", alias="API_URL")

    def ensure_cache_dir(self) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor so every module shares one Settings instance."""
    return Settings()


# Convenience singleton for simple imports: ``from config import settings``.
settings = get_settings()
