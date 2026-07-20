"""Pydantic models (CLAUDE.md §8c).

Two groups:
  * Structured-output schemas the LLM is forced to fill (commercial filter,
    merge proposal, synthesized fields).
  * The final Portfolio contract returned by the API.

``size_index`` is DETERMINISTIC — computed in code, never invented by the LLM
(§8b). It is therefore absent from the LLM synthesis schema and attached later.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---- Commercial filter (§7) ----------------------------------------------
class CommercialVerdict(BaseModel):
    """One topic's commercial-targetability verdict."""

    article: str = Field(description="The article title being judged (verbatim).")
    keep: bool = Field(description="True if a brand could plausibly target this audience.")
    reason: str = Field(description="One short clause justifying the decision.")


class CommercialVerdicts(BaseModel):
    """Batched output: one verdict per input article."""

    verdicts: list[CommercialVerdict]


# ---- Merge loop (§8a) -----------------------------------------------------
class MergeProposal(BaseModel):
    """The LLM's proposed merge of two-or-more current groups by shared intent."""

    should_merge: bool = Field(
        description="True only if a genuinely coherent audience results."
    )
    group_ids: list[int] = Field(
        default_factory=list,
        description="The ids of the current groups to merge (>=2). Empty if should_merge is false.",
    )
    rationale: str = Field(
        description="Why these groups share a consumer intent, or why no merge is beneficial."
    )


# ---- Synthesize (§8b) -----------------------------------------------------
Level = Literal["high", "medium", "low"]


class BuyingPowerDimensions(BaseModel):
    """The four scored dimensions of buying power (LLM judgment).

    The overall level is DERIVED from these in code (see synthesize.derive_level),
    not chosen by the model — the same deterministic principle as size_index.
    """

    purchase_intent: Level = Field(description="Actively in/near a buying cycle?")
    purchase_intent_reason: str
    transaction_value: Level = Field(description="Typical spend when they buy.")
    transaction_value_reason: str
    advertiser_demand: Level = Field(description="How many brand categories would compete.")
    advertiser_demand_reason: str
    timing_urgency: Level = Field(description="Event/moment making them valuable now?")
    timing_urgency_reason: str


class BuyingPower(BaseModel):
    """Final buying-power block. ``level`` is derived in code from ``dimensions``."""

    level: Level  # DERIVED deterministically from dimensions (not by the LLM)
    dimensions: BuyingPowerDimensions
    brand_categories: list[str] = Field(
        description="3-5 concrete brand/product categories that would target this audience."
    )
    rationale: str = Field(description="One-line justification tying the four scores together.")


class SynthesizedAudience(BaseModel):
    """LLM-produced fields for one audience.

    FLAT on purpose: the four dimension scores are top-level fields (not a nested
    object), because function-calling structured output fills a flat schema far
    more reliably than a nested sub-object (Haiku dropped the nested object). The
    nested BuyingPowerDimensions is reassembled in code. NO overall ``level`` and
    NO ``size_index`` — both are computed in code, not by the model.
    """

    name: str = Field(description="Catchy, market-friendly taxonomy label.")
    description: str = Field(
        description="Why this group is trending NOW, grounded in the member topics + spikes."
    )
    # Four scored dimensions (each high/medium/low) + one-line justifications.
    purchase_intent: Level = Field(description="Actively in/near a buying cycle?")
    purchase_intent_reason: str = Field(description="One line justifying purchase_intent.")
    transaction_value: Level = Field(description="Typical spend when they buy.")
    transaction_value_reason: str = Field(description="One line justifying transaction_value.")
    advertiser_demand: Level = Field(description="How many brand categories would compete.")
    advertiser_demand_reason: str = Field(description="One line justifying advertiser_demand.")
    timing_urgency: Level = Field(description="Event/moment making them valuable now?")
    timing_urgency_reason: str = Field(description="One line justifying timing_urgency.")
    brand_categories: list[str] = Field(
        description="3-5 SPECIFIC categories (a buyer could name 2+ real companies each)."
    )
    rationale: str = Field(description="One line tying the four dimension scores together.")
    is_coherent: bool = Field(
        default=True,
        description="False if these topics do not form a real, marketable audience (drop it).",
    )

    def to_dimensions(self) -> BuyingPowerDimensions:
        """Reassemble the nested dimensions object from the flat fields."""
        return BuyingPowerDimensions(
            purchase_intent=self.purchase_intent,
            purchase_intent_reason=self.purchase_intent_reason,
            transaction_value=self.transaction_value,
            transaction_value_reason=self.transaction_value_reason,
            advertiser_demand=self.advertiser_demand,
            advertiser_demand_reason=self.advertiser_demand_reason,
            timing_urgency=self.timing_urgency,
            timing_urgency_reason=self.timing_urgency_reason,
        )


# ---- Final portfolio contract (§8c) --------------------------------------
class AudienceSegment(BaseModel):
    name: str
    description: str
    size_index: float  # deterministic, attached in code (§8b)
    buying_power: BuyingPower
    member_articles: list[str]


class Portfolio(BaseModel):
    week_start: str
    week_end: str
    segments: list[AudienceSegment]
    newly_emerging: list[str]
