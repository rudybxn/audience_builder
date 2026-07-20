"""Embeddings + agglomerative clustering (CLAUDE.md §6) — DETERMINISTIC base grouping.

Pipeline: embed(title + short_description) → L2-normalize → AgglomerativeClustering
(metric='cosine', linkage='average', distance_threshold=T, n_clusters=None) →
drop singleton/tiny clusters as residual noise.

Why agglomerative and not k-means/HDBSCAN (do NOT change this — §6):
  * k-means needs `k`, forces every point into a cluster, assumes round blobs —
    wrong for unknown, noisy trending data.
  * HDBSCAN's edge is native noise labeling, but our noise is already stripped
    upstream (velocity floor + namespace/adult filter + tiny-cluster drop), so
    that advantage is redundant here; it would add a UMAP dep + nondeterminism
    that hurts a recorded demo.
  * Agglomerative gives determinism, zero extra deps (sklearn), no `k`, and an
    inspectable dendrogram (cut via `distance_threshold`, so cluster count emerges).

Clustering answers "what co-trends" (topics). The LLM layer (agent/) lifts topics
into marketable audiences by shared intent — a leap embeddings alone won't make.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np

from config import Settings, get_settings
from engine.enrich import embedding_text
from engine.trending import TrendingCandidate


@dataclass
class TopicCluster:
    """A deterministic base cluster: a set of co-trending articles (a topic)."""

    cluster_id: int
    members: list[TrendingCandidate] = field(default_factory=list)

    @property
    def week_views(self) -> int:
        return sum(m.week_views for m in self.members)

    @property
    def titles(self) -> list[str]:
        return [m.title_readable() for m in self.members]

    def preview(self, n: int = 6) -> str:
        return ", ".join(self.titles[:n])


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    """Load (and cache) the local sentence-transformers embedder.

    Imported lazily so the rest of the engine can be used/tested without torch.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_candidates(
    candidates: list[TrendingCandidate], settings: Optional[Settings] = None
) -> np.ndarray:
    """Embed ``title — description`` for each candidate, then L2-normalize.

    Returns an ``(n, d)`` float32 array. Encoding is deterministic for a fixed
    model + input order.
    """
    settings = settings or get_settings()
    model = _load_model(settings.embedding_model)
    texts = [embedding_text(c) for c in candidates]
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalize so cosine == dot product
    )
    return np.asarray(vectors, dtype=np.float32)


def cluster_candidates(
    candidates: list[TrendingCandidate], settings: Optional[Settings] = None
) -> list[TopicCluster]:
    """Group candidates into topic clusters; drop singleton/tiny clusters.

    Sets ``.cluster_id`` on each surviving candidate. Deterministic: same input
    order + threshold → same clusters.
    """
    settings = settings or get_settings()
    if not candidates:
        return []

    # A single candidate can't form a >=min_cluster_size cluster; short-circuit.
    if len(candidates) == 1:
        return []

    from sklearn.cluster import AgglomerativeClustering

    vectors = embed_candidates(candidates, settings)

    model = AgglomerativeClustering(
        n_clusters=None,                       # no k — cut the dendrogram instead
        distance_threshold=settings.distance_threshold,
        metric="cosine",
        linkage="average",
    )
    labels = model.fit_predict(vectors)

    # Group by label.
    buckets: dict[int, list[TrendingCandidate]] = {}
    for cand, label in zip(candidates, labels):
        buckets.setdefault(int(label), []).append(cand)

    # Drop tiny clusters (residual noise). Re-id survivors 0..N-1 by size desc
    # for stable, readable ids.
    kept = [
        members
        for members in buckets.values()
        if len(members) >= settings.min_cluster_size
    ]
    kept.sort(key=lambda members: sum(m.week_views for m in members), reverse=True)

    clusters: list[TopicCluster] = []
    for new_id, members in enumerate(kept):
        # Keep members ordered by week_views desc for readable previews.
        members.sort(key=lambda m: m.week_views, reverse=True)
        for m in members:
            m.cluster_id = new_id
        clusters.append(TopicCluster(cluster_id=new_id, members=members))
    return clusters


if __name__ == "__main__":
    # Build-order step 3 (part 2): print base clusters; confirm coherent topics.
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
    clusters = cluster_candidates(enriched, s)
    print(f"Formed {len(clusters)} topic clusters (threshold={s.distance_threshold}):\n")
    for c in clusters:
        print(f"  [{c.cluster_id}] ({len(c.members)} arts, {c.week_views:,} views)  {c.preview()}")
