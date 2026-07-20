"""Deterministic noise filter (CLAUDE.md §5a).

Rule-based only — NO LLM. Strips non-article namespaces, structural pages,
adult content, obvious disambiguation titles, and a small denylist of perennial
always-top articles. Separate from the *commercial* filter (§7), which is LLM
judgment about targetability.

Adult-content policy (validated against a live top-1000 sample — see README
"tuning"): naive substring matching is WRONG. It would kill legitimate commercial
titles that merely contain "xxx"/"sex":
    XXXX_(beer), XXX_(Kendrick_Lamar_song), XXX_(film_series),
    XXX:_Return_of_Xander_Cage, XXX_(2002_film), XXXTentacion (a musician)
So we use a two-part rule that scored 9/9 recall with 0 false positives on the
sample: a HIGH-PRECISION porn-term regex + an EXACT-MATCH set for the few
ambiguous short titles. Steady-state adult noise the rules miss is caught anyway
by the velocity gate (§5), since perennial porn pages don't spike.
"""

from __future__ import annotations

import re

# Namespace prefixes that are never encyclopedic article content.
# Titles use the underscore form, e.g. "Wikipedia:About".
NAMESPACE_PREFIXES: tuple[str, ...] = (
    "Special:",
    "Wikipedia:",
    "Portal:",
    "Help:",
    "Template:",
    "Template_talk:",
    "Category:",
    "File:",
    "Draft:",
    "Module:",
    "MediaWiki:",
    "Talk:",
    "User:",
    "User_talk:",
    "Book:",
)

# Exact titles that are structural, not topical.
EXACT_DROP: frozenset[str] = frozenset(
    {
        "Main_Page",
        "-",  # the API sometimes emits this placeholder
    }
)

# Perennial always-top articles: portals/megasites people hit constantly
# regardless of the news cycle, plus the annual "Deaths_in_YYYY" indexes.
# Kept short and conservative — the velocity gate (§5) catches most perennials;
# this handles the few that also happen to spike or sit near the floor.
PERENNIAL_DENYLIST: frozenset[str] = frozenset(
    {
        "Wikipedia",
        "YouTube",
        "Facebook",
        "Google",
        "Instagram",
        "Twitter",
        "X_(social_network)",
        "Reddit",
        "Wordle",
        "ChatGPT",
        "United_States",
        "India",
        "Cleopatra",
        "Deaths_in_2024",
        "Deaths_in_2025",
        "Deaths_in_2026",
        "Deaths_in_2027",
    }
)

# HIGH-PRECISION adult terms: these strings essentially never occur in a
# non-adult title, so a substring match here is safe.
ADULT_TERM_RE = re.compile(
    r"(porn|xhamster|xvideos|xnxx|onlyfans|hentai|nsfw|brazzers|redtube|youporn)",
    re.IGNORECASE,
)

# EXACT-match adult titles: short/ambiguous words where substring matching would
# cause false positives (e.g. "XXX" vs "XXXX_(beer)"). Match the whole title only.
ADULT_EXACT: frozenset[str] = frozenset(
    {
        ".xxx",
        "XXX",
        "Sex",
        "Sexual_intercourse",
        "Nudity",
        "Nude",
        "Masturbation",
    }
)

# Substrings that mark disambiguation pages. (enrich.py can additionally drop
# pages whose REST summary ``type == "disambiguation"``.)
DISAMBIGUATION_MARKERS: tuple[str, ...] = ("(disambiguation)",)


def is_adult(title: str) -> bool:
    """True if the title is adult content, using the validated two-part rule."""
    if title in ADULT_EXACT:
        return True
    return bool(ADULT_TERM_RE.search(title))


def is_noise(title: str) -> bool:
    """True if ``title`` should be dropped by deterministic rule."""
    if title in EXACT_DROP or title in PERENNIAL_DENYLIST:
        return True
    if title.startswith(NAMESPACE_PREFIXES):
        return True
    if is_adult(title):
        return True
    lower = title.lower()
    if any(marker in lower for marker in DISAMBIGUATION_MARKERS):
        return True
    return False


def filter_candidates(
    candidates: dict[str, int]
) -> tuple[dict[str, int], list[str]]:
    """Split a ``{title: week_views}`` pool into survivors and dropped titles.

    Returns ``(survivors, dropped)`` where ``dropped`` is the list of titles
    removed by rule (useful for logging / the tuning eval evidence).
    """
    survivors: dict[str, int] = {}
    dropped: list[str] = []
    for title, views in candidates.items():
        if is_noise(title):
            dropped.append(title)
        else:
            survivors[title] = views
    return survivors, dropped
