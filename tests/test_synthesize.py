"""Tests for synthesize (agent/synthesize.py, CLAUDE.md §8b).

Covers the two things the LLM must NOT decide — both computed in code:
  * buying-power ``level`` derived from the four dimension scores (weighted rule),
  * ``size_index`` normalized against the retained portfolio's total views.
Plus the refusal path (incoherent groups are dropped).
"""

from __future__ import annotations

import pytest

from agent.merge import AudienceGroup
from agent.schemas import BuyingPowerDimensions, SynthesizedAudience
from agent.synthesize import derive_level, synthesize_portfolio
from tests.conftest import StubLLM, make_candidate, patch_structured


# ---- derive_level: the weighted deterministic rule ------------------------
def _dims(pi, tv, ad, tu) -> BuyingPowerDimensions:
    return BuyingPowerDimensions(
        purchase_intent=pi, purchase_intent_reason="r",
        transaction_value=tv, transaction_value_reason="r",
        advertiser_demand=ad, advertiser_demand_reason="r",
        timing_urgency=tu, timing_urgency_reason="r",
    )


@pytest.mark.parametrize(
    "pi,tv,ad,tu,expected",
    [
        ("high", "high", "high", "high", "high"),       # 12
        ("low", "low", "low", "low", "low"),            # 0
        ("medium", "medium", "medium", "medium", "medium"),  # 6
        ("medium", "high", "high", "high", "high"),     # 2+4+2+2 = 10 (premium live event)
        ("high", "high", "low", "low", "high"),         # 4+4+0+0 = 8 (boundary -> high)
        ("low", "low", "high", "medium", "low"),        # 0+0+2+1 = 3 (boundary -> low)
        ("low", "low", "high", "high", "medium"),       # 0+0+2+2 = 4 (-> medium)
    ],
)
def test_derive_level_weighted_rule(pi, tv, ad, tu, expected):
    assert derive_level(_dims(pi, tv, ad, tu)) == expected


def test_purchase_and_value_count_double():
    # Same soft dims; flipping the two hard money signals moves the tier.
    hard_high = derive_level(_dims("high", "high", "low", "low"))    # 8 -> high
    hard_low = derive_level(_dims("low", "low", "high", "high"))     # 4 -> medium
    assert hard_high == "high"
    assert hard_low == "medium"


# ---- synthesize_portfolio: stubbed LLM ------------------------------------
def _synth(name, pi, tv, ad, tu, *, coherent=True) -> SynthesizedAudience:
    return SynthesizedAudience(
        name=name,
        description=f"{name} description grounded in signal",
        purchase_intent=pi, purchase_intent_reason="r",
        transaction_value=tv, transaction_value_reason="r",
        advertiser_demand=ad, advertiser_demand_reason="r",
        timing_urgency=tu, timing_urgency_reason="r",
        brand_categories=["cat a", "cat b", "cat c"],
        rationale="ties the scores together",
        is_coherent=coherent,
    )


def _group(gid, article, views) -> AudienceGroup:
    return AudienceGroup(group_id=gid, members=[make_candidate(article, views)])


def test_size_index_is_deterministic_share_of_retained_views(monkeypatch, settings):
    groups = [_group(0, "Big", 300_000), _group(1, "Small", 100_000)]
    stub = StubLLM(
        [
            _synth("Big Audience", "high", "high", "high", "high"),
            _synth("Small Audience", "low", "low", "low", "low"),
        ]
    )
    patch_structured(monkeypatch, "agent.synthesize.structured", stub)

    segments = synthesize_portfolio(groups, settings)
    by_name = {s.name: s for s in segments}

    # 300k / 400k = 75.0 ; 100k / 400k = 25.0 ; sums to 100.
    assert by_name["Big Audience"].size_index == 75.0
    assert by_name["Small Audience"].size_index == 25.0
    assert round(sum(s.size_index for s in segments), 1) == 100.0


def test_level_is_derived_in_code_not_from_llm(monkeypatch, settings):
    groups = [_group(0, "Premium", 200_000)]
    # LLM only scores dimensions; all-high must derive to "high".
    stub = StubLLM([_synth("Premium Audience", "high", "high", "high", "high")])
    patch_structured(monkeypatch, "agent.synthesize.structured", stub)

    (seg,) = synthesize_portfolio(groups, settings)
    assert seg.buying_power.level == "high"
    assert seg.buying_power.level == derive_level(seg.buying_power.dimensions)
    assert seg.member_articles == ["Premium"]


def test_incoherent_group_is_dropped_and_index_renormalizes(monkeypatch, settings):
    groups = [
        _group(0, "Good1", 300_000),
        _group(1, "Blob", 500_000),      # marked incoherent -> dropped
        _group(2, "Good2", 100_000),
    ]
    stub = StubLLM(
        [
            _synth("Good One", "high", "high", "high", "high"),
            _synth("Vague Blob", "medium", "medium", "medium", "medium", coherent=False),
            _synth("Good Two", "low", "low", "low", "low"),
        ]
    )
    patch_structured(monkeypatch, "agent.synthesize.structured", stub)

    segments = synthesize_portfolio(groups, settings)
    names = {s.name for s in segments}

    assert "Vague Blob" not in names             # refusal over hallucination
    assert names == {"Good One", "Good Two"}
    # Index renormalizes against retained-only total (300k + 100k = 400k).
    by_name = {s.name: s for s in segments}
    assert by_name["Good One"].size_index == 75.0
    assert by_name["Good Two"].size_index == 25.0


def test_empty_groups_returns_empty(settings):
    assert synthesize_portfolio([], settings) == []
