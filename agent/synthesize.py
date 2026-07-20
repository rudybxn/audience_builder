"""LLM synthesize step (CLAUDE.md §8b) + DETERMINISTIC size index.

For each final audience group the LLM produces name / description / buying_power
(grounded in the signal). Incoherent groups are dropped (refusal over
hallucination). The size_index is computed in CODE, never by the model:

    size_index = sum(week_views of the audience's articles)
               / sum(week_views of ALL portfolio articles)   -> scaled to 0..100
"""

from __future__ import annotations

from typing import Optional

from config import Settings, get_settings
from agent.llm import structured
from agent.prompts import SYNTHESIZE_SYSTEM, SYNTHESIZE_USER
from agent.schemas import (
    AudienceSegment,
    BuyingPower,
    BuyingPowerDimensions,
    SynthesizedAudience,
)
from agent.merge import AudienceGroup


_POINTS = {"high": 2, "medium": 1, "low": 0}


def derive_level(dims: BuyingPowerDimensions) -> str:
    """DETERMINISTIC, WEIGHTED buying-power level from the four dimension scores (§8b).

    A weighted score, not a flat vote or a hard gate: ``purchase_intent`` and
    ``transaction_value`` are the HARD money signals and count DOUBLE;
    ``advertiser_demand`` and ``timing_urgency`` are SOFT context and count once.
    (high=2, medium=1, low=0 per dimension.)

        score = 2*purchase_intent + 2*transaction_value
              + advertiser_demand + timing_urgency          # range 0..12

      * high   = score >= 8
      * low    = score <= 3
      * medium = otherwise

    This lets a premium live/release audience (high transaction_value + high
    advertiser_demand + high timing) reach HIGH even at *medium* purchase_intent
    — a viewing audience can still be a top-tier ad opportunity — while a passive,
    low-spend, niche audience stays low. Fixed + auditable.
    """
    score = (
        2 * _POINTS[dims.purchase_intent]
        + 2 * _POINTS[dims.transaction_value]
        + _POINTS[dims.advertiser_demand]
        + _POINTS[dims.timing_urgency]
    )
    if score >= 8:
        return "high"
    if score <= 3:
        return "low"
    return "medium"


def _format_members(group: AudienceGroup) -> str:
    """One line per member: title — desc (week_views, spike)."""
    lines = []
    for m in group.members:
        lines.append(
            f"- {m.title_readable()} — {m.description or '(no description)'} "
            f"[{m.week_views:,} weekly views, spike x{m.spike:.1f}]"
        )
    return "\n".join(lines)


def synthesize_portfolio(
    groups: list[AudienceGroup], settings: Optional[Settings] = None
) -> list[AudienceSegment]:
    """Synthesize each group into an AudienceSegment with a deterministic size index.

    Drops groups the LLM marks incoherent. The size index is normalized against
    the TOTAL views of all *retained* portfolio articles (0..100 scale).
    """
    settings = settings or get_settings()
    if not groups:
        return []

    llm = structured(SynthesizedAudience, settings)

    # First pass: synthesize + decide coherence.
    synthesized: list[tuple[AudienceGroup, SynthesizedAudience]] = []
    for g in groups:
        messages = [
            ("system", SYNTHESIZE_SYSTEM),
            ("human", SYNTHESIZE_USER.format(members=_format_members(g))),
        ]
        try:
            out: SynthesizedAudience = llm.invoke(messages)
        except Exception as exc:
            print(f"[synthesize] group {g.group_id} failed ({exc}); skipping")
            continue
        if not out.is_coherent:
            print(f"[synthesize] dropped incoherent group {g.group_id}: {g.preview()}")
            continue
        synthesized.append((g, out))

    if not synthesized:
        return []

    # Deterministic size index: normalize against the retained portfolio's total.
    total_views = sum(g.week_views for g, _ in synthesized) or 1

    segments: list[AudienceSegment] = []
    for g, out in synthesized:
        size_index = round(100.0 * g.week_views / total_views, 1)
        # Reassemble the nested dimensions, then derive the LEVEL in code.
        dims = out.to_dimensions()
        buying_power = BuyingPower(
            level=derive_level(dims),
            dimensions=dims,
            brand_categories=out.brand_categories,
            rationale=out.rationale,
        )
        segments.append(
            AudienceSegment(
                name=out.name,
                description=out.description,
                size_index=size_index,
                buying_power=buying_power,
                member_articles=[m.article for m in g.members],
            )
        )

    # Rank as a priority list for a media buyer: buying-power tier first
    # (high -> medium -> low), then reach (size_index) descending within each tier.
    _LEVEL_RANK = {"high": 0, "medium": 1, "low": 2}
    segments.sort(key=lambda s: (_LEVEL_RANK[s.buying_power.level], -s.size_index))
    return segments


if __name__ == "__main__":
    # Build-order step 5 (part 2): assemble synthesized segments for the pinned week.
    from engine.clustering import cluster_candidates
    from engine.enrich import Enricher
    from engine.trending import detect_trending
    from engine.wikimedia_client import resolve_week_end
    from agent.commercial_filter import classify_commercial
    from agent.merge import merge_clusters

    s = get_settings()
    end = resolve_week_end(s)
    result = detect_trending(end, settings=s)
    enricher = Enricher(s)
    try:
        enriched, _ = enricher.enrich(result.candidates)
    finally:
        enricher.close()
    kept, _ = classify_commercial(enriched, s)
    clusters = cluster_candidates(kept, s)
    groups = merge_clusters(clusters, s)
    segments = synthesize_portfolio(groups, s)
    print(f"\n=== PORTFOLIO ({len(segments)} segments) ===\n")
    for seg in segments:
        print(f"## {seg.name}  (size {seg.size_index}, buying power: {seg.buying_power.level})")
        print(f"   {seg.description}")
        print(f"   brands: {', '.join(seg.buying_power.brand_categories)}")
        print(f"   members: {', '.join(a.replace('_', ' ') for a in seg.member_articles)}\n")
