"""Generate the before/after trending tuning evidence (CLAUDE.md §10 step 2).

Wikipedia's `top` endpoint returns *most-viewed*, not *trending*. This script
makes that concrete by writing a side-by-side markdown table to
``eval/tuning_evidence.md``:

  * BEFORE — the raw weekly `top` union (most-viewed), noise-filtered, ranked by
    raw volume. This is what you get with NO velocity — the naive approach.
  * AFTER  — the shipped trending stage: same pool, but gated on volume + velocity
    and ranked by ``score = log(week_views) * log(spike)``.

Both are computed against the on-disk ``.cache/`` (no live calls) for the pinned
week, so the before/after is reproducible and demo-safe. The diff IS the tuning
eval evidence the spec asks us to save.

Usage:
    python -m eval.gen_tuning_evidence
"""

from __future__ import annotations

from pathlib import Path

from config import get_settings
from engine.filters import filter_candidates
from engine.trending import detect_trending
from engine.wikimedia_client import WikimediaClient

TOP_ROWS = 20


def _raw_most_viewed(week_end: str, settings) -> list[tuple[str, int]]:
    """The naive 'trending' list: weekly top union, noise-filtered, by raw views.

    Uses only the cached daily top lists — no per-article baseline fetch — so it
    stays fully offline.
    """
    with WikimediaClient(settings) as client:
        pool = client.weekly_top_union(week_end)
    survivors, _dropped = filter_candidates(pool)
    ranked = sorted(survivors.items(), key=lambda kv: kv[1], reverse=True)
    return ranked


def generate() -> str:
    settings = get_settings()
    week_end = settings.target_week_end or "2026-07-17"

    out: list[str] = []
    out.append("# Trending tuning evidence (before / after)\n\n")
    out.append(
        "Reproduce with `python -m eval.gen_tuning_evidence`. Runs against the "
        f"pinned week **{week_end}** using the on-disk `.cache/` (no live calls).\n\n"
        "Wikipedia's `top` endpoint returns *most-viewed*, not *trending*. Trending "
        "is **velocity** (this week vs. a trailing baseline), which we compute in "
        "`engine/trending.py`. The two lists below make the difference concrete: the "
        "naive most-viewed ranking vs. the velocity-aware one the pipeline ships.\n"
    )

    # BEFORE — raw most-viewed.
    raw = _raw_most_viewed(week_end, settings)
    out.append("\n## BEFORE — raw most-viewed (no velocity)\n\n")
    out.append(
        "The weekly `top` union, noise-filtered, ranked by **raw week views**. "
        "This is the naive approach — it rewards whatever is simply popular.\n\n"
    )
    out.append("| # | week views | topic |\n|--:|--:|:--|\n")
    for i, (title, views) in enumerate(raw[:TOP_ROWS], 1):
        out.append(f"| {i} | {views:,} | {title.replace('_', ' ')} |\n")

    # AFTER — tuned, velocity-aware trending.
    r = detect_trending(week_end, settings=settings)
    out.append(
        f"\n## AFTER — velocity-aware trending  "
        f"(`V_FLOOR={settings.v_floor:,}`, `R_MIN={settings.r_min}`)\n\n"
    )
    out.append(
        f"Same pool, gated on volume **and** velocity, ranked by "
        f"`score = log(week_views) * log(spike)`. "
        f"survivors gated: **{len(r.candidates)}**  ·  "
        f"net-new: **{len(r.newly_emerging)}**  ·  "
        f"dropped by noise filter: **{len(r.dropped_by_filter)}**\n\n"
    )
    out.append("| # | score | spike | week views | topic |\n")
    out.append("|--:|--:|--:|--:|:--|\n")
    for i, c in enumerate(r.candidates[:TOP_ROWS], 1):
        out.append(
            f"| {i} | {c.score:.1f} | x{c.spike:.1f} | "
            f"{c.week_views:,} | {c.title_readable()} |\n"
        )

    out.append(
        "\n## Read-out\n\n"
        "In BEFORE, the biggest raw-volume pages float to the top regardless of "
        "whether interest actually *moved* this week. AFTER folds the spike ratio "
        "into the score, so a medium-volume page with a sharp spike (a genuine "
        "emerging trend) can outrank a bigger but flatter page, and pure-volume "
        "pages with weak velocity are demoted. That reordering — plus the "
        "`V_FLOOR` / `R_MIN` gates — is where the list turns into something a "
        "marketer would call *trending* rather than merely *popular*. "
        "`V_FLOOR=50k / R_MIN=2.5` is the shipped default in `config.py`.\n"
    )
    return "".join(out)


if __name__ == "__main__":
    md = generate()
    dest = Path(__file__).with_name("tuning_evidence.md")
    dest.write_text(md)
    print(f"wrote {dest} ({dest.stat().st_size} bytes)")
