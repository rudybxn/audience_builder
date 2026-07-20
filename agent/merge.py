"""LLM merge step (CLAUDE.md §8a) — guarded agentic loop.

Input: the deterministic base topic clusters. Output: a smaller set of AUDIENCE
segments, each grouping one or more topic clusters by shared consumer intent.

This is an explicit guarded loop (LangChain calls, no framework). Each iteration
the LLM proposes ONE merge of two-or-more current groups; we validate it against
the guards before accepting.

Loop guards (all required by the spec):
  * Monotonic progress — an accepted merge must strictly reduce the group count;
    no-op / single-group proposals are rejected.
  * State-hash cycle detection — hash the grouping state; if a proposed post-merge
    state was already seen, reject it (prevents oscillation).
  * Iteration cap — hard bound on LLM calls.
  * Minimum-coherence floor — never merge below ``merge_min_groups`` groups, so the
    loop cannot collapse everything into one "General Consumers" blob.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from config import Settings, get_settings
from agent.llm import structured
from agent.prompts import MERGE_SYSTEM, MERGE_USER
from agent.schemas import MergeProposal
from engine.clustering import TopicCluster
from engine.trending import TrendingCandidate


@dataclass
class AudienceGroup:
    """A working group during the merge loop: one or more topic clusters."""

    group_id: int
    members: list[TrendingCandidate] = field(default_factory=list)

    @property
    def week_views(self) -> int:
        return sum(m.week_views for m in self.members)

    @property
    def titles(self) -> list[str]:
        return [m.title_readable() for m in self.members]

    def preview(self, n: int = 8) -> str:
        return ", ".join(self.titles[:n])


def _state_hash(groups: list[AudienceGroup]) -> frozenset[frozenset[str]]:
    """Order-independent hash of the grouping: a set of member-title sets."""
    return frozenset(frozenset(g.titles) for g in groups)


def _format_groups(groups: list[AudienceGroup]) -> str:
    return "\n".join(f"{g.group_id}: {g.preview()}" for g in groups)


def merge_clusters(
    clusters: list[TopicCluster], settings: Optional[Settings] = None
) -> list[AudienceGroup]:
    """Run the guarded merge loop; return the final audience groups."""
    settings = settings or get_settings()

    # Seed: one group per base cluster.
    groups: list[AudienceGroup] = [
        AudienceGroup(group_id=i, members=list(c.members))
        for i, c in enumerate(clusters)
    ]
    if len(groups) <= settings.merge_min_groups:
        return groups

    llm = structured(MergeProposal, settings)
    seen: set = {_state_hash(groups)}

    for iteration in range(settings.merge_max_iters):
        # Coherence floor: stop before collapsing into a blob.
        if len(groups) <= settings.merge_min_groups:
            break

        messages = [
            ("system", MERGE_SYSTEM),
            ("human", MERGE_USER.format(groups=_format_groups(groups))),
        ]
        try:
            proposal: MergeProposal = llm.invoke(messages)
        except Exception as exc:
            print(f"[merge] iteration {iteration} failed ({exc}); stopping")
            break

        if not proposal.should_merge:
            break  # no beneficial merge remains

        # --- validate against guards ---
        ids = [gid for gid in dict.fromkeys(proposal.group_ids)]  # dedupe, keep order
        id_to_group = {g.group_id: g for g in groups}
        chosen = [id_to_group[i] for i in ids if i in id_to_group]

        # Monotonic progress: need >=2 real groups to actually reduce the count.
        if len(chosen) < 2:
            print(f"[merge] iteration {iteration}: rejected no-op (ids={proposal.group_ids})")
            break

        # Build the candidate post-merge state.
        merged_members: list[TrendingCandidate] = []
        for g in chosen:
            merged_members.extend(g.members)
        survivors = [g for g in groups if g.group_id not in {g.group_id for g in chosen}]
        new_group = AudienceGroup(group_id=max(id_to_group) + 1, members=merged_members)
        candidate_state = survivors + [new_group]

        # Cycle detection: reject a state we've already visited.
        h = _state_hash(candidate_state)
        if h in seen:
            print(f"[merge] iteration {iteration}: rejected cycle (state already seen)")
            break

        # Accept.
        groups = candidate_state
        seen.add(h)
        print(
            f"[merge] iteration {iteration}: merged {ids} -> "
            f"{len(groups)} groups | {proposal.rationale[:80]}"
        )

    # Stable ordering by size for readable output; re-id 0..N-1.
    groups.sort(key=lambda g: g.week_views, reverse=True)
    for new_id, g in enumerate(groups):
        g.group_id = new_id
        g.members.sort(key=lambda m: m.week_views, reverse=True)
    return groups


if __name__ == "__main__":
    # Build-order step 5 (part 1): run the guarded loop on the pinned week.
    from engine.clustering import cluster_candidates
    from engine.enrich import Enricher
    from engine.trending import detect_trending
    from engine.wikimedia_client import resolve_week_end
    from agent.commercial_filter import classify_commercial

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
    print(f"\nStarting merge from {len(clusters)} base clusters...\n")
    groups = merge_clusters(clusters, s)
    print(f"\n=== {len(groups)} AUDIENCE GROUPS ===")
    for g in groups:
        print(f"  [{g.group_id}] ({g.week_views:,} views)  {g.preview()}")
