"""Shared test fixtures + stubs.

All tests are OFFLINE and DETERMINISTIC: no Wikimedia calls, no LLM calls. The
network-bound engine step (``detect_trending``) is driven with a fake client, and
every LLM step is driven with a scripted ``StubLLM`` patched over
``agent.<module>.structured``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the repo root importable ("import config", "from engine...") no matter
# where pytest is launched from.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_settings  # noqa: E402
from engine.trending import TrendingCandidate, _score  # noqa: E402


# ---- settings -------------------------------------------------------------
@pytest.fixture
def settings():
    """A Settings copy pinned to known test knobs (independent of the live .env)."""
    return get_settings().model_copy(
        update=dict(
            v_floor=50_000,
            r_min=2.5,
            baseline_weeks=4,
            baseline_floor=1_000,
            net_new_baseline_max=500,
            top_n_candidates=80,
            distance_threshold=0.55,
            min_cluster_size=2,
            merge_min_groups=3,
            merge_max_iters=20,
        )
    )


# ---- candidate factory ----------------------------------------------------
def make_candidate(
    article: str,
    week_views: int,
    *,
    spike: float = 5.0,
    baseline_mean: float = 1_000.0,
    description: str = "",
    is_net_new: bool = False,
) -> TrendingCandidate:
    """Build a TrendingCandidate with a consistent score for tests."""
    return TrendingCandidate(
        article=article,
        week_views=week_views,
        baseline_mean=baseline_mean,
        spike=spike,
        score=_score(week_views, spike),
        is_net_new=is_net_new,
        description=description,
    )


@pytest.fixture
def candidate_factory():
    return make_candidate


# ---- scripted stub LLM ----------------------------------------------------
class StubLLM:
    """Stands in for ``structured(schema).invoke(messages)``.

    Returns the scripted results in order; records the call count.
    """

    def __init__(self, returns):
        self._returns = list(returns)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if not self._returns:
            raise AssertionError("StubLLM invoked more times than scripted")
        return self._returns.pop(0)


def patch_structured(monkeypatch, module_path: str, stub: StubLLM) -> StubLLM:
    """Patch ``<module_path>.structured`` so it yields ``stub`` for any schema."""
    monkeypatch.setattr(module_path, lambda schema, settings=None: stub)
    return stub
