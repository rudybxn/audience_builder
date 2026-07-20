"""Tests for the guarded merge loop (agent/merge.py, CLAUDE.md §8a).

Every required guard is exercised with a scripted stub LLM:
  * monotonic progress (no-op / single-group proposals rejected),
  * coherence floor (never merges below merge_min_groups),
  * a valid merge strictly reduces the group count,
  * the state-hash primitive is order-independent (cycle-detection substrate).
"""

from __future__ import annotations

from agent.merge import AudienceGroup, _state_hash, merge_clusters
from agent.schemas import MergeProposal
from engine.clustering import TopicCluster
from tests.conftest import StubLLM, make_candidate, patch_structured


def _clusters(n: int) -> list[TopicCluster]:
    """n single-article clusters with distinct, trackable views."""
    return [
        TopicCluster(cluster_id=i, members=[make_candidate(f"Art_{i}", (i + 1) * 100)])
        for i in range(n)
    ]


def test_valid_merge_reduces_group_count(monkeypatch, settings):
    stub = StubLLM(
        [
            MergeProposal(should_merge=True, group_ids=[0, 1], rationale="shared intent"),
            MergeProposal(should_merge=False, group_ids=[], rationale="nothing left"),
        ]
    )
    patch_structured(monkeypatch, "agent.merge.structured", stub)

    groups = merge_clusters(_clusters(5), settings)

    assert len(groups) == 4                       # 5 -> 4 after one merge
    merged = max(groups, key=lambda g: len(g.members))
    assert {m.article for m in merged.members} == {"Art_0", "Art_1"}
    assert stub.calls == 2


def test_no_op_single_group_proposal_rejected(monkeypatch, settings):
    stub = StubLLM(
        [MergeProposal(should_merge=True, group_ids=[0], rationale="only one group")]
    )
    patch_structured(monkeypatch, "agent.merge.structured", stub)

    groups = merge_clusters(_clusters(4), settings)

    assert len(groups) == 4                        # unchanged: a 1-group merge is a no-op
    assert stub.calls == 1


def test_coherence_floor_returns_immediately(monkeypatch, settings):
    # Already at the floor (merge_min_groups=3) -> no LLM call, no collapse.
    stub = StubLLM([])
    patch_structured(monkeypatch, "agent.merge.structured", stub)

    groups = merge_clusters(_clusters(3), settings)

    assert len(groups) == 3
    assert stub.calls == 0


def test_loop_stops_at_floor_not_below(monkeypatch, settings):
    # From 4 groups with a floor of 3: one merge is allowed, then the loop halts
    # before collapsing into a blob (it never invokes a second time).
    stub = StubLLM(
        [MergeProposal(should_merge=True, group_ids=[0, 1], rationale="ok")]
    )
    patch_structured(monkeypatch, "agent.merge.structured", stub)

    groups = merge_clusters(_clusters(4), settings)

    assert len(groups) == 3                         # stopped exactly at the floor
    assert stub.calls == 1


def test_state_hash_is_order_independent():
    a = AudienceGroup(0, [make_candidate("Solar_panel", 1), make_candidate("Heat_pump", 2)])
    b = AudienceGroup(1, [make_candidate("Messi", 3)])
    # Same grouping, different group order + different member order -> same hash.
    a2 = AudienceGroup(9, [make_candidate("Heat_pump", 2), make_candidate("Solar_panel", 1)])
    b2 = AudienceGroup(8, [make_candidate("Messi", 3)])
    assert _state_hash([a, b]) == _state_hash([b2, a2])

    # A genuinely different grouping hashes differently.
    merged = AudienceGroup(2, a.members + b.members)
    assert _state_hash([a, b]) != _state_hash([merged])


def test_audience_group_week_views_sums_members():
    g = AudienceGroup(0, [make_candidate("A", 100), make_candidate("B", 250)])
    assert g.week_views == 350
