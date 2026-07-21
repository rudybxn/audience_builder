"""Hybrid trending heuristic.

The ``top`` endpoint returns *most-viewed*, not *trending*. Trending is velocity,
which we compute here: weekly views vs a trailing baseline. Two gates (volume +
velocity), a zero-baseline guard that routes genuinely net-new pages into their
own bucket instead of ranking them by an inflated ratio, then a score.

Nothing here calls an LLM; same inputs → same ranked output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

from config import Settings, get_settings
from engine.filters import filter_candidates
from engine.wikimedia_client import WikimediaClient, _parse_date


@dataclass
class TrendingCandidate:
    """One survivor of the trending gates, with its computed signal."""

    article: str
    week_views: int
    baseline_mean: float          # mean weekly views over the baseline window
    spike: float                  # week_views / floored baseline
    score: float                  # log(week_views) * log(spike)
    is_net_new: bool = False      # genuinely new page (near-zero history)
    description: str = ""         # filled in later by enrich.py
    cluster_id: int = -1          # filled in later by clustering.py

    def title_readable(self) -> str:
        return self.article.replace("_", " ")


@dataclass
class TrendingResult:
    """Output of the trending stage."""

    week_start: str
    week_end: str
    candidates: list[TrendingCandidate]           # ranked, capped at TOP_N
    newly_emerging: list[TrendingCandidate] = field(default_factory=list)
    dropped_by_filter: list[str] = field(default_factory=list)
    considered: int = 0                            # survivors evaluated by gates


def _spike_and_flags(
    week_views: int, baseline_mean: float, settings: Settings
) -> tuple[float, bool]:
    """Compute the floored spike ratio and whether the page is net-new.

    A page whose baseline is at/under ``NET_NEW_BASELINE_MAX`` has (near-)zero
    history: its ratio would be meaningless/infinite, so we flag it net-new and
    still floor the denominator so any computed spike stays finite.
    """
    is_net_new = baseline_mean <= settings.net_new_baseline_max
    denom = max(baseline_mean, float(settings.baseline_floor))
    spike = week_views / denom
    return spike, is_net_new


def _score(week_views: int, spike: float) -> float:
    """Rank score: log(week_views) * log(spike). Rewards big AND fast."""
    return math.log(max(week_views, 1)) * math.log(max(spike, 1.0000001))


def detect_trending(
    week_end: str | date,
    client: Optional[WikimediaClient] = None,
    settings: Optional[Settings] = None,
) -> TrendingResult:
    """Run the full §5 heuristic for the 7-day week ending ``week_end``.

    Steps: weekly union → deterministic filter → per-article baseline →
    volume gate → velocity gate → net-new routing → score/sort/cap.
    """
    settings = settings or get_settings()
    owns_client = client is None
    client = client or WikimediaClient(settings)
    try:
        end = _parse_date(week_end)
        start = end - timedelta(days=6)
        wk_start_s, wk_end_s = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

        # 1) candidate pool = weekly union of daily top lists, summed views.
        pool = client.weekly_top_union(end)
        # 2) deterministic noise filter.
        survivors, dropped = filter_candidates(pool)

        ranked: list[TrendingCandidate] = []
        net_new: list[TrendingCandidate] = []

        # 4) volume gate first (cheap, no network), THEN cap how many per-article
        # baselines we fetch. Each baseline is a throttled network call; fetching
        # one per gated survivor is hundreds of sequential calls on a cold week
        # (minutes -> client timeouts). We take the top BASELINE_FETCH_CAP by
        # weekly views (kept well above TOP_N_CANDIDATES so real contenders survive).
        gated = [(a, v) for a, v in survivors.items() if v >= settings.v_floor]
        gated.sort(key=lambda kv: kv[1], reverse=True)
        evaluated = gated[: settings.baseline_fetch_cap]

        for article, week_views in evaluated:
            # 3) trailing baseline for velocity.
            baseline_mean = client.baseline_weekly_mean(
                article, start, settings.baseline_weeks
            )
            spike, is_net_new = _spike_and_flags(week_views, baseline_mean, settings)

            if is_net_new:
                # 6) route net-new pages to their own bucket (don't rank by ratio).
                net_new.append(
                    TrendingCandidate(
                        article=article,
                        week_views=week_views,
                        baseline_mean=baseline_mean,
                        spike=spike,
                        score=_score(week_views, spike),
                        is_net_new=True,
                    )
                )
                continue

            # 5) velocity gate.
            if spike < settings.r_min:
                continue

            ranked.append(
                TrendingCandidate(
                    article=article,
                    week_views=week_views,
                    baseline_mean=baseline_mean,
                    spike=spike,
                    score=_score(week_views, spike),
                    is_net_new=False,
                )
            )

        # 7) score, sort desc, cap.
        ranked.sort(key=lambda c: c.score, reverse=True)
        capped = ranked[: settings.top_n_candidates]

        # Net-new: surface the highest-volume ones (they have no meaningful spike
        # to rank by), also capped so the bucket stays readable.
        net_new.sort(key=lambda c: c.week_views, reverse=True)
        net_new = net_new[: settings.top_n_candidates]

        return TrendingResult(
            week_start=wk_start_s,
            week_end=wk_end_s,
            candidates=capped,
            newly_emerging=net_new,
            dropped_by_filter=dropped,
            considered=len(survivors),
        )
    finally:
        if owns_client:
            client.close()


if __name__ == "__main__":
    # Build-order step 2: print ranked survivors for the pinned week.
    from engine.wikimedia_client import resolve_week_end

    s = get_settings()
    end = resolve_week_end(s)
    result = detect_trending(end, settings=s)
    print(
        f"Week {result.week_start} .. {result.week_end} | "
        f"V_FLOOR={s.v_floor} R_MIN={s.r_min} | "
        f"survivors_considered={result.considered} "
        f"dropped_by_filter={len(result.dropped_by_filter)}"
    )
    print(f"\n=== TOP {len(result.candidates)} TRENDING (by score) ===")
    for i, c in enumerate(result.candidates[:40], 1):
        print(
            f"{i:>3}. {c.score:5.1f}  x{c.spike:6.1f}  "
            f"{c.week_views:>9,}  {c.title_readable()}"
        )
    print(f"\n=== NEWLY EMERGING (net-new, top {min(15, len(result.newly_emerging))}) ===")
    for c in result.newly_emerging[:15]:
        print(f"     {c.week_views:>9,}  base={c.baseline_mean:>8.0f}  {c.title_readable()}")
