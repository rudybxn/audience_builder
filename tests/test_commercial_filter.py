"""Tests for the batched commercial-relevance filter (agent/commercial_filter.py, §7).

The LLM is stubbed; we assert the keep/drop wiring and the default-keep safety net.
"""

from __future__ import annotations

from agent.commercial_filter import classify_commercial
from agent.schemas import CommercialVerdict, CommercialVerdicts
from tests.conftest import StubLLM, make_candidate, patch_structured


def test_drops_non_commercial_and_default_keeps_unjudged(monkeypatch, settings):
    cands = [
        make_candidate("Solar_panel", 120_000),
        make_candidate("2016_Nice_truck_attack", 90_000),
        make_candidate("Jannik_Sinner", 1_000_000),
        make_candidate("Mystery_Topic", 70_000),   # no verdict returned -> default keep
    ]
    scripted = CommercialVerdicts(
        verdicts=[
            CommercialVerdict(article="Solar_panel", keep=True, reason="home upgrade intent"),
            CommercialVerdict(article="2016_Nice_truck_attack", keep=False, reason="tragedy"),
            CommercialVerdict(article="Jannik_Sinner", keep=True, reason="sports fandom"),
        ]
    )
    stub = StubLLM([scripted])
    patch_structured(monkeypatch, "agent.commercial_filter.structured", stub)

    kept, verdicts = classify_commercial(cands, settings)
    kept_titles = [c.article for c in kept]

    assert "2016_Nice_truck_attack" not in kept_titles      # dropped by verdict
    assert kept_titles == ["Solar_panel", "Jannik_Sinner", "Mystery_Topic"]  # order preserved
    assert len(verdicts) == 3
    assert stub.calls == 1                                    # single batch


def test_empty_input_short_circuits(monkeypatch, settings):
    # No candidates -> no LLM call at all.
    stub = StubLLM([])
    patch_structured(monkeypatch, "agent.commercial_filter.structured", stub)
    kept, verdicts = classify_commercial([], settings)
    assert kept == [] and verdicts == []
    assert stub.calls == 0


def test_batch_failure_keeps_the_batch(monkeypatch, settings):
    class BoomLLM(StubLLM):
        def invoke(self, messages):
            self.calls += 1
            raise RuntimeError("transport error")

    stub = BoomLLM([])
    patch_structured(monkeypatch, "agent.commercial_filter.structured", stub)
    cands = [make_candidate("Solar_panel", 120_000), make_candidate("Heat_pump", 90_000)]

    kept, verdicts = classify_commercial(cands, settings)
    # A failed batch must not silently delete real signal.
    assert [c.article for c in kept] == ["Solar_panel", "Heat_pump"]
    assert verdicts == []
