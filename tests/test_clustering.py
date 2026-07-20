"""Tests for embeddings + agglomerative clustering (engine/clustering.py, §6).

Uses the real local ``all-MiniLM-L6-v2`` embedder (free, offline, deterministic).
Assertions are structural + one robust semantic grouping check, so they don't
depend on exact float distances.
"""

from __future__ import annotations

from engine.clustering import cluster_candidates
from tests.conftest import make_candidate


def _eco_and_outlier():
    return [
        make_candidate("Solar_panel", 300_000,
                       description="device that converts sunlight into electricity"),
        make_candidate("Heat_pump", 250_000,
                       description="system that transfers heat to warm or cool a home"),
        make_candidate("Home_battery", 200_000,
                       description="battery for storing energy from home solar panels"),
        make_candidate("Taylor_Swift", 900_000,
                       description="American singer-songwriter and pop musician"),
    ]


def test_empty_and_singleton_inputs(settings):
    assert cluster_candidates([], settings) == []
    assert cluster_candidates([make_candidate("Solo", 60_000)], settings) == []


def test_tiny_clusters_dropped_and_ids_assigned(settings):
    clusters = cluster_candidates(_eco_and_outlier(), settings)

    # Every surviving cluster meets the minimum size.
    assert clusters, "expected at least one cluster"
    for c in clusters:
        assert len(c.members) >= settings.min_cluster_size
        # cluster_id is stamped onto members and matches the cluster.
        for m in c.members:
            assert m.cluster_id == c.cluster_id

    clustered_titles = {m.article for c in clusters for m in c.members}
    # The lone unrelated pop-star page can't form a >=2 cluster -> dropped.
    assert "Taylor_Swift" not in clustered_titles


def test_semantically_related_items_group_together(settings):
    clusters = cluster_candidates(_eco_and_outlier(), settings)
    label = {m.article: c.cluster_id for c in clusters for m in c.members}

    # At least two of the three eco-home concepts land in the SAME cluster — the
    # semantic point (related items co-cluster) without pinning an exact pair.
    eco_labels = [label[a] for a in ("Solar_panel", "Heat_pump", "Home_battery") if a in label]
    assert len(eco_labels) >= 2
    assert len(set(eco_labels)) < len(eco_labels)   # some pair shares a cluster


def test_clustering_is_deterministic(settings):
    def signature(cands):
        clusters = cluster_candidates(cands, settings)
        return sorted(
            tuple(sorted(m.article for m in c.members)) for c in clusters
        )

    assert signature(_eco_and_outlier()) == signature(_eco_and_outlier())
