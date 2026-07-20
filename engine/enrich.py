"""Short-description enrichment (CLAUDE.md §4, tier-1 — not optional).

Titles alone produce mushy clusters ("Odyssey" vs "Odysseus" vs "Homer" look
unrelated as bare tokens). We fetch a one-line description per candidate from the
Wikipedia REST summary endpoint and embed ``"title — description"`` downstream.

The summary payload also carries a ``type`` field, so this stage doubles as a
reliable disambiguation filter: pages with ``type == "disambiguation"`` are
dropped here (more accurate than the title-substring heuristic in filters.py).

Every response is cached to disk (via the shared WikimediaClient cache path).
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from pathlib import Path
from typing import Optional

from config import Settings, get_settings
from engine.trending import TrendingCandidate
from engine.wikimedia_client import WIKI_REST_SUMMARY, WikimediaClient


class Enricher:
    """Fetches + caches one-line descriptions for candidate articles."""

    def __init__(self, settings: Optional[Settings] = None,
                 client: Optional[WikimediaClient] = None):
        self.settings = settings or get_settings()
        self._own_client = client is None
        self.client = client or WikimediaClient(self.settings)
        self.cache_dir = self.settings.ensure_cache_dir() / "summaries"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        if self._own_client:
            self.client.close()

    def _cache_path(self, article: str) -> Path:
        key = hashlib.sha256(article.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{key}.json"

    def fetch_summary(self, article: str) -> dict:
        """Return ``{description, extract, type}`` for one article (cached).

        Missing pages (404) return empty strings and ``type == "missing"``.
        """
        cache_path = self._cache_path(article)
        if cache_path.exists():
            return json.loads(cache_path.read_text())

        encoded = urllib.parse.quote(article, safe="")
        url = f"{WIKI_REST_SUMMARY}/{encoded}"
        # Reuse the shared client's cached GET (User-Agent + throttle included).
        data = self.client._get_json(url, allow_404=True)
        if not data:
            summary = {"description": "", "extract": "", "type": "missing"}
        else:
            summary = {
                "description": data.get("description", "") or "",
                # First sentence of the extract is enough context for embedding.
                "extract": (data.get("extract", "") or "").strip(),
                "type": data.get("type", "standard"),
            }
        cache_path.write_text(json.dumps(summary))
        return summary

    def enrich(
        self, candidates: list[TrendingCandidate]
    ) -> tuple[list[TrendingCandidate], list[str]]:
        """Attach descriptions to candidates; drop disambiguation pages.

        Returns ``(enriched, dropped_disambiguation_titles)``. Each surviving
        candidate gets ``.description`` set to the best short text available
        (short description preferred, else the first clause of the extract).
        """
        enriched: list[TrendingCandidate] = []
        dropped: list[str] = []
        for cand in candidates:
            summary = self.fetch_summary(cand.article)
            if summary.get("type") == "disambiguation":
                dropped.append(cand.article)
                continue
            desc = summary.get("description") or ""
            if not desc:
                # Fall back to the first sentence of the extract.
                extract = summary.get("extract") or ""
                desc = extract.split(". ")[0][:160]
            cand.description = desc
            enriched.append(cand)
        return enriched, dropped


def embedding_text(cand: TrendingCandidate) -> str:
    """The string fed to the embedder: readable title + short description."""
    title = cand.title_readable()
    if cand.description:
        return f"{title} — {cand.description}"
    return title


if __name__ == "__main__":
    # Build-order step 3 (part 1): enrich the trending survivors and print them.
    from engine.trending import detect_trending
    from engine.wikimedia_client import resolve_week_end

    s = get_settings()
    end = resolve_week_end(s)
    result = detect_trending(end, settings=s)
    enricher = Enricher(s)
    try:
        enriched, dropped = enricher.enrich(result.candidates)
    finally:
        enricher.close()
    print(f"Enriched {len(enriched)} candidates; dropped {len(dropped)} disambiguation pages.\n")
    for c in enriched[:30]:
        print(f"  {c.title_readable()}  —  {c.description or '(no description)'}")
