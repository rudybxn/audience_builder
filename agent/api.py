"""FastAPI backend (CLAUDE.md §6, build step 6).

Exposes ``POST /portfolio`` which runs the full pipeline and returns a Portfolio.
The orchestration lives here — it wires the deterministic engine layer to the
LLM agent layer in the order from the spec's data flow:

  top-list -> filters -> trending -> enrich -> embed+cluster -> commercial filter
  -> LLM merge -> LLM synthesize + size index -> Portfolio

The OpenRouter key is read server-side only (via config, inside agent/). The
frontend calls this API over HTTP and never holds a key.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import Settings, get_settings
from agent.commercial_filter import classify_commercial
from agent.merge import merge_clusters
from agent.schemas import Portfolio
from agent.synthesize import synthesize_portfolio
from engine.clustering import cluster_candidates
from engine.enrich import Enricher
from engine.trending import detect_trending
from engine.wikimedia_client import WikimediaClient, resolve_week_end


class PortfolioRequest(BaseModel):
    """Request body for POST /portfolio. All fields optional (sane config defaults)."""

    week_end: Optional[str] = Field(
        default=None, description="Target week end YYYY-MM-DD. Defaults to config/today-lag."
    )
    # Optional per-request overrides of the tuning knobs (else config defaults).
    v_floor: Optional[int] = None
    r_min: Optional[float] = None
    distance_threshold: Optional[float] = None
    top_n_candidates: Optional[int] = None


def _settings_with_overrides(req: PortfolioRequest) -> Settings:
    """Return a Settings copy with any per-request overrides applied."""
    base = get_settings()
    overrides = {
        k: v
        for k, v in {
            "v_floor": req.v_floor,
            "r_min": req.r_min,
            "distance_threshold": req.distance_threshold,
            "top_n_candidates": req.top_n_candidates,
        }.items()
        if v is not None
    }
    if not overrides:
        return base
    return base.model_copy(update=overrides)


def build_portfolio(req: PortfolioRequest) -> Portfolio:
    """Run the whole pipeline for one week and return the Portfolio."""
    settings = _settings_with_overrides(req)
    week_end = req.week_end or resolve_week_end(settings).strftime("%Y-%m-%d")

    client = WikimediaClient(settings)
    try:
        # 1) deterministic: top-list -> filters -> trending gates.
        trending = detect_trending(week_end, client=client, settings=settings)

        # 2) enrich survivors with short descriptions (drops disambiguation pages).
        enricher = Enricher(settings, client=client)
        enriched, _dropped = enricher.enrich(trending.candidates)

        # 3) LLM commercial-relevance filter (batched).
        kept, _verdicts = classify_commercial(enriched, settings)

        # 4) deterministic base clustering (embeddings + agglomerative).
        clusters = cluster_candidates(kept, settings)

        # 5) LLM guarded merge -> audience groups.
        groups = merge_clusters(clusters, settings)

        # 6) LLM synthesize + deterministic size index.
        segments = synthesize_portfolio(groups, settings)
    finally:
        client.close()

    return Portfolio(
        week_start=trending.week_start,
        week_end=trending.week_end,
        segments=segments,
        newly_emerging=[c.article for c in trending.newly_emerging],
    )


app = FastAPI(
    title="Audience Trend Miner",
    description="Reads what the public is suddenly reading on Wikipedia and mines "
    "marketable audience segments.",
    version="1.0.0",
)


class TrendingItem(BaseModel):
    article: str
    title: str
    week_views: int
    spike: float
    score: float
    is_net_new: bool


class TrendingResponse(BaseModel):
    week_start: str
    week_end: str
    considered: int
    dropped_by_filter: int
    candidates: list[TrendingItem]
    newly_emerging: list[TrendingItem]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/meta")
def meta() -> dict:
    """Config the dashboard needs to build its controls (no secrets).

    Lets the frontend populate the week picker + tuning-slider defaults from the
    server's actual config, so it never hardcodes them or imports config (which
    holds the key). ``default_week_end`` is 'this week' — the latest week with
    data (today − CLOSING_LAG_DAYS), or a pinned demo week if one is set.
    """
    s = get_settings()
    latest = resolve_week_end(s)
    return {
        "default_week_end": latest.strftime("%Y-%m-%d"),
        "closing_lag_days": s.closing_lag_days,
        "pinned_week_end": s.target_week_end,  # non-null only if a demo pin is set
        # Most recent 8 week-end dates (7-day spacing) for the picker dropdown.
        "recent_week_ends": [
            (latest - timedelta(days=7 * i)).strftime("%Y-%m-%d") for i in range(8)
        ],
        "defaults": {
            "v_floor": s.v_floor,
            "r_min": s.r_min,
            "distance_threshold": s.distance_threshold,
            "top_n_candidates": s.top_n_candidates,
        },
    }


@app.post("/trending", response_model=TrendingResponse)
def trending(req: PortfolioRequest) -> TrendingResponse:
    """Deterministic raw trending list (no LLM) — powers the left side of the dashboard."""
    settings = _settings_with_overrides(req)
    week_end = req.week_end or resolve_week_end(settings).strftime("%Y-%m-%d")
    try:
        result = detect_trending(week_end, settings=settings)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"trending failed: {exc}")

    def to_item(c) -> TrendingItem:
        return TrendingItem(
            article=c.article,
            title=c.title_readable(),
            week_views=c.week_views,
            spike=round(c.spike, 2),
            score=round(c.score, 3),
            is_net_new=c.is_net_new,
        )

    return TrendingResponse(
        week_start=result.week_start,
        week_end=result.week_end,
        considered=result.considered,
        dropped_by_filter=len(result.dropped_by_filter),
        candidates=[to_item(c) for c in result.candidates],
        newly_emerging=[to_item(c) for c in result.newly_emerging],
    )


@app.post("/portfolio", response_model=Portfolio)
def portfolio(req: PortfolioRequest) -> Portfolio:
    """Run the pipeline for the requested week and return the Emerging Audience Portfolio."""
    try:
        return build_portfolio(req)
    except RuntimeError as exc:  # e.g. missing OPENROUTER_API_KEY
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:  # noqa: BLE001 — surface a readable error to the client
        raise HTTPException(status_code=502, detail=f"pipeline failed: {exc}")
