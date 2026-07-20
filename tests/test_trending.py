"""Tests for the hybrid trending heuristic (engine/trending.py, CLAUDE.md §5).

Driven by a FAKE Wikimedia client so the gates/scoring/net-new routing are
exercised deterministically with zero network calls.
"""

from __future__ import annotations

import math

from engine.trending import _score, _spike_and_flags, detect_trending


# ---- pure helpers ---------------------------------------------------------
def test_score_negligible_when_no_spike():
    # spike == 1.0 => log(spike) ~ 0 (denominator floored to avoid log(0)), so the
    # score is negligible regardless of volume: a flat page barely scores.
    assert _score(1_000_000, 1.0) < 1e-3
    # And a real spike at the same volume scores far higher.
    assert _score(1_000_000, 5.0) > 1.0


def test_score_monotonic_in_volume_and_spike():
    base = _score(100_000, 5.0)
    assert _score(200_000, 5.0) > base      # more volume -> higher
    assert _score(100_000, 10.0) > base     # more spike  -> higher


def test_score_matches_formula():
    assert _score(100_000, 5.0) == math.log(100_000) * math.log(5.0)


def test_spike_floors_denominator_and_flags_net_new(settings):
    # Zero baseline: denominator floored to baseline_floor, flagged net-new.
    spike, is_net_new = _spike_and_flags(80_000, 0.0, settings)
    assert is_net_new is True
    assert spike == 80_000 / settings.baseline_floor    # 80_000 / 1_000 == 80.0

    # Healthy baseline above the net-new cap: not net-new.
    spike2, net2 = _spike_and_flags(100_000, 2_000.0, settings)
    assert net2 is False
    assert spike2 == 50.0


# ---- fake client + full stage ---------------------------------------------
class FakeClient:
    """Minimal stand-in exposing only what detect_trending calls."""

    def __init__(self, pool: dict[str, int], baselines: dict[str, float]):
        self._pool = pool
        self._baselines = baselines

    def weekly_top_union(self, week_end):
        return dict(self._pool)

    def baseline_weekly_mean(self, article, week_start, baseline_weeks=None):
        return self._baselines.get(article, 0.0)

    def close(self):
        pass


def test_detect_trending_gates_route_and_rank(settings):
    pool = {
        "Big_Spiker": 100_000,      # vol ok, spike 100 -> KEEP (ranked)
        "Flat_Popular": 200_000,    # vol ok, spike ~1  -> velocity gate drops it
        "Low_Volume": 10_000,       # below V_FLOOR     -> dropped before baseline
        "Net_New": 80_000,          # zero history      -> newly_emerging bucket
        "Main_Page": 5_000_000,     # noise filter drops it (never gated)
    }
    baselines = {
        "Big_Spiker": 1_000.0,      # spike 100
        "Flat_Popular": 200_000.0,  # spike ~1.0 -> < R_MIN
        "Net_New": 0.0,             # net-new
    }
    client = FakeClient(pool, baselines)

    result = detect_trending("2026-07-17", client=client, settings=settings)

    ranked = {c.article for c in result.candidates}
    net_new = {c.article for c in result.newly_emerging}

    assert "Big_Spiker" in ranked
    assert "Flat_Popular" not in ranked      # failed velocity gate
    assert "Low_Volume" not in ranked        # failed volume gate
    assert "Net_New" in net_new              # routed to its own bucket
    assert "Net_New" not in ranked
    assert "Main_Page" in result.dropped_by_filter
    # Window is the 7 days ending on week_end.
    assert result.week_start == "2026-07-11"
    assert result.week_end == "2026-07-17"


def test_detect_trending_respects_top_n_cap(settings):
    small = settings.model_copy(update=dict(top_n_candidates=2, v_floor=1))
    pool = {f"Art_{i}": 60_000 + i for i in range(5)}
    baselines = {a: 1_000.0 for a in pool}    # spike ~60 for all -> all pass gates
    result = detect_trending(
        "2026-07-17", client=FakeClient(pool, baselines), settings=small
    )
    assert len(result.candidates) == 2       # capped
    # Kept the two highest-scoring survivors, sorted descending.
    scores = [c.score for c in result.candidates]
    assert scores == sorted(scores, reverse=True)
