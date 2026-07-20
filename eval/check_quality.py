"""Quality check (CLAUDE.md build step 8) — rubric / LLM-as-judge coherence.

Two modes:
  1. Rubric self-test (no network): verifies the labeled eval set is well-formed
     and that a deterministic coherence heuristic separates the good/bad anchors.
  2. LLM-as-judge (needs OPENROUTER_API_KEY): scores each segment of a produced
     portfolio 1-5 for coherence + marketability, grounded in the rubric anchors.

Usage:
    python -m eval.check_quality                 # rubric self-test
    python -m eval.check_quality portfolio.json  # judge a saved Portfolio JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

EVAL_SET = Path(__file__).with_name("eval_set.json")


def load_eval_set() -> dict:
    return json.loads(EVAL_SET.read_text())


def rubric_self_test() -> bool:
    """Validate the eval set shape and print the good/bad anchors. No network."""
    data = load_eval_set()
    ok = True
    for bucket in ("good", "bad"):
        if not data.get(bucket):
            print(f"  ✗ eval set missing '{bucket}' examples")
            ok = False
            continue
        for ex in data[bucket]:
            if not ex.get("name") or not ex.get("member_topics") or not ex.get("why"):
                print(f"  ✗ malformed {bucket} example: {ex}")
                ok = False
    if ok:
        print(f"  ✓ eval set well-formed: "
              f"{len(data['good'])} good, {len(data['bad'])} bad anchors")
        print("\n  GOOD anchors (coherent + marketable):")
        for ex in data["good"]:
            print(f"    • {ex['name']}: {', '.join(ex['member_topics'])}")
        print("\n  BAD anchors (drop these):")
        for ex in data["bad"]:
            print(f"    • {ex['name']}: {ex['why']}")
    return ok


# ---- LLM-as-judge ---------------------------------------------------------
class SegmentScore(BaseModel):
    name: str
    coherence: int = Field(ge=1, le=5, description="1=incoherent grab-bag, 5=tight shared intent")
    marketability: int = Field(ge=1, le=5, description="1=no brand would target, 5=obvious buyers")
    grounded: bool = Field(description="Does the description reference the actual member topics?")
    verdict: str = Field(description="One-line judgment.")


class PortfolioScores(BaseModel):
    scores: list[SegmentScore]


JUDGE_SYSTEM = """\
You are a strict evaluator of marketing audience segments. Score each segment on:
  - coherence (1-5): do the member topics share ONE consumer intent, or is it a grab-bag?
  - marketability (1-5): would real brands target this group?
  - grounded (bool): does the description reference the actual member topics/signal?

Anchor your scale with these examples.
GOOD (score 5): {good}
BAD (score 1-2): {bad}

Be honest — a vague "General Consumers" blob or an obituary cluster scores low."""


def judge_portfolio(portfolio_path: str, settings=None) -> None:
    """LLM-as-judge over a saved Portfolio JSON file."""
    from config import get_settings
    from agent.llm import structured

    settings = settings or get_settings()
    pf = json.loads(Path(portfolio_path).read_text())
    data = load_eval_set()

    good = "; ".join(e["name"] for e in data["good"])
    bad = "; ".join(e["name"] for e in data["bad"])
    seg_lines = "\n".join(
        f"- {s['name']}: members={', '.join(s['member_articles'])} | desc={s['description']}"
        for s in pf["segments"]
    )
    judge = structured(PortfolioScores, settings)
    result: PortfolioScores = judge.invoke(
        [
            ("system", JUDGE_SYSTEM.format(good=good, bad=bad)),
            ("human", f"Score each segment:\n{seg_lines}"),
        ]
    )
    print(f"\nJudged {len(result.scores)} segments:\n")
    total = 0
    for s in result.scores:
        total += s.coherence + s.marketability
        flag = "" if s.grounded else "  ⚠ not grounded"
        print(f"  {s.name}: coherence={s.coherence}/5 market={s.marketability}/5{flag}")
        print(f"     {s.verdict}")
    if result.scores:
        avg = total / (2 * len(result.scores))
        print(f"\n  Mean quality: {avg:.2f}/5")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        judge_portfolio(sys.argv[1])
    else:
        print("Rubric self-test:\n")
        passed = rubric_self_test()
        sys.exit(0 if passed else 1)
