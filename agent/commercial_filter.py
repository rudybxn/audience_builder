"""LLM commercial-relevance filter (CLAUDE.md §7) — batched.

Classifies each trending topic as commercially targetable or not, dropping
deaths, tragedies, and pure breaking-news no brand would target. Runs on the
enriched topic candidates before clustering feeds the merge step.

Cheap + batched: topics are sent in chunks of ``llm_batch_size``. Robust to a
model returning fewer/renamed verdicts — anything unmatched defaults to KEEP
(so a flaky judgment never silently deletes real signal; the merge/synthesize
steps can still drop it later).
"""

from __future__ import annotations

from typing import Optional

from config import Settings, get_settings
from agent.llm import structured
from agent.prompts import COMMERCIAL_FILTER_SYSTEM, COMMERCIAL_FILTER_USER
from agent.schemas import CommercialVerdict, CommercialVerdicts
from engine.trending import TrendingCandidate


def _batch(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def classify_commercial(
    candidates: list[TrendingCandidate], settings: Optional[Settings] = None
) -> tuple[list[TrendingCandidate], list[CommercialVerdict]]:
    """Return ``(kept_candidates, all_verdicts)``.

    ``all_verdicts`` is returned for logging/eval evidence. Candidates whose
    verdict is missing default to kept.
    """
    settings = settings or get_settings()
    if not candidates:
        return [], []

    llm = structured(CommercialVerdicts, settings)
    by_title = {c.article: c for c in candidates}
    verdict_by_title: dict[str, CommercialVerdict] = {}

    for chunk in _batch(candidates, settings.llm_batch_size):
        items = "\n".join(
            f"- {c.article} — {c.description or '(no description)'}" for c in chunk
        )
        messages = [
            ("system", COMMERCIAL_FILTER_SYSTEM),
            ("human", COMMERCIAL_FILTER_USER.format(items=items)),
        ]
        try:
            result: CommercialVerdicts = llm.invoke(messages)
        except Exception as exc:  # keep the whole batch on a transport/parse failure
            print(f"[commercial_filter] batch failed ({exc}); keeping {len(chunk)} topics")
            continue
        for v in result.verdicts:
            if v.article in by_title:
                verdict_by_title[v.article] = v

    kept: list[TrendingCandidate] = []
    for c in candidates:
        v = verdict_by_title.get(c.article)
        if v is None or v.keep:  # default-keep when unjudged
            kept.append(c)

    return kept, list(verdict_by_title.values())


if __name__ == "__main__":
    # Build-order step 4 check: print keep/drop decisions for the pinned week.
    from engine.clustering import cluster_candidates
    from engine.enrich import Enricher
    from engine.trending import detect_trending
    from engine.wikimedia_client import resolve_week_end

    s = get_settings()
    end = resolve_week_end(s)
    result = detect_trending(end, settings=s)
    enricher = Enricher(s)
    try:
        enriched, _ = enricher.enrich(result.candidates)
    finally:
        enricher.close()
    kept, verdicts = classify_commercial(enriched, s)
    print(f"Commercial filter: kept {len(kept)} / {len(enriched)} topics\n")
    for v in verdicts:
        mark = "KEEP" if v.keep else "DROP"
        print(f"  [{mark}] {v.article} — {v.reason}")
