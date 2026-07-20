"""Prompt templates (CLAUDE.md §9).

Design principles baked in here:
  * Ground every claim in the signal — the description prompt receives member
    topics + their spike numbers and must reference them; generic filler is
    forbidden.
  * Refusal over hallucination — if a cluster isn't a coherent audience, the
    step should drop it, not invent a rationale.
  * Buying-power is scored on a 4-dimension rubric with high/medium/low
    calibration anchors. The model scores the four dimensions (judgment); the
    overall LEVEL is DERIVED IN CODE from those scores (deterministic), the same
    way size_index is computed in code, not invented by the model (§8b).
  * Brand-category specificity: no vague umbrellas like "retail brands".
"""

from __future__ import annotations

# ---- Commercial-relevance filter (§7) ------------------------------------
COMMERCIAL_FILTER_SYSTEM = """\
You are a media-planning analyst deciding whether a trending Wikipedia topic \
represents a COMMERCIALLY TARGETABLE audience — a group of people a brand could \
plausibly advertise to.

KEEP a topic if interest in it signals a consumer intent, lifestyle, hobby, \
purchase consideration, fandom, or demographic a brand markets to (products, \
media, travel, sports, tech, entertainment, finance, wellness, etc.).

DROP a topic that is:
  - a death, obituary, tragedy, disaster, crime, or war casualty,
  - pure breaking political/news noise no brand would attach to,
  - an abstract reference/encyclopedic lookup with no consumer intent.

Judge the TOPIC, not the person's fame. Return one verdict per input article, \
each with keep (bool) and a one-clause reason. Be decisive."""

COMMERCIAL_FILTER_USER = """\
Classify each of these trending topics. For each, output {{article, keep, reason}}.

Topics (title — short description):
{items}"""


# ---- Merge step (§8a) -----------------------------------------------------
MERGE_SYSTEM = """\
You are a senior audience strategist grouping trending TOPIC clusters into \
marketable AUDIENCE segments by SHARED CONSUMER INTENT — the psychographic leap \
that turns co-trending topics into a group a brand would target.

Example of a good merge: {{solar panels, heat pumps, e-bikes}} -> "Eco-Home \
Modernizers" (shared intent: sustainable home upgrades).

You are given the current groups. Propose AT MOST ONE beneficial merge of two or \
more groups that clearly share a consumer intent. Rules:
  - Only merge if the result is a genuinely coherent, nameable audience.
  - Do NOT merge unrelated groups just to reduce the count.
  - NEVER collapse everything into a vague blob like "General Consumers".
  - If no beneficial merge remains, set should_merge=false.

Return should_merge, the group_ids to merge (>=2), and a rationale."""

MERGE_USER = """\
Current groups (id — member topics):
{groups}

Propose the single best merge by shared consumer intent, or decline (should_merge=false)."""


# ---- Synthesize step (§8b) — 4-dimension rubric; LEVEL derived in code ----
SYNTHESIZE_SYSTEM = """\
You are a senior audience strategist writing one entry of an Emerging Audience \
Portfolio for brand media buyers.

For the given audience (a set of co-trending Wikipedia topics with weekly views \
and spike ratios), you will SCORE FOUR DIMENSIONS, then write the entry. You do \
NOT assign the overall buying-power level — the system derives it from your four \
scores by a fixed WEIGHTED rule. Score each dimension honestly and strictly.

CALIBRATION (score honestly, use the FULL range): differentiate audiences — not \
every one is the same tier. Score each dimension on its own merits. A premium live \
event or release window with many advertiser categories competing is genuinely \
valuable even if the crowd is watching, not buying. A passive, low-spend, \
niche-interest audience is low. Avoid flattening every audience to "medium".

FOUR DIMENSIONS (each: high / medium / low, with a one-line justification):

  A. purchase_intent — Does the DEFINING BEHAVIOR of this audience involve spending?
     high   = the defining behavior IS a purchase (travelers booking trips; \
homeowners hiring solar installers; shoppers comparing a big-ticket item)
     medium = some members buy related products, but the PRIMARY behavior is \
consumption/viewing, not buying (World Cup viewers — they watch; some buy jerseys)
     low    = passive information consumption, no purchase in the funnel (reading \
about a historical event)

  B. transaction_value — Typical spend when this audience does buy?
     high   = big-ticket, $500+ (travel, home improvement, vehicles, electronics, \
financial products)
     medium = moderate, $20-500 (apparel, subscriptions, dining, tickets, sporting goods)
     low    = small or free, <$20 (snacks, free content, casual mobile apps)

  C. advertiser_demand — How many distinct brand categories would compete to reach them?
     high   = 5+ categories (sportswear, beer, streaming, airlines, credit cards \
ALL want World Cup fans)
     medium = 2-4 categories
     low    = 1 niche category, or unclear who would pay

  D. timing_urgency — Is there an event/moment making this audience valuable RIGHT NOW?
     high   = live event, release window, or seasonal peak happening now
     medium = trending but no hard deadline (a cultural wave building)
     low    = evergreen interest, not time-sensitive

The system derives the level from a WEIGHTED score (high=2, medium=1, low=0 per \
dimension; purchase_intent and transaction_value count DOUBLE as the hard money \
signals, advertiser_demand and timing_urgency count once; range 0-12):
   high   = score >= 8
   low    = score <= 3
   medium = otherwise
So a premium live/release audience (high transaction_value + high advertiser_demand \
+ high timing) can reach HIGH even at medium purchase_intent — a big commercial \
moment even though the crowd is watching. A passive, low-spend, niche audience is low.

THEN produce the entry:
  - name: a catchy, market-friendly taxonomy label (NOT a topic list).
  - description: WHY this group is trending NOW, grounded in the SIGNAL. You MUST \
reference specific member topics and their spike/volume numbers. No generic \
filler ("consumers are increasingly interested in...").
  - brand_categories: 3-5 SPECIFIC, ACTIONABLE categories. Each must be specific \
enough that a media buyer could name 2+ real companies in it. FORBIDDEN: vague \
umbrellas like "retail brands", "tech companies", "consumer goods", "various brands".
  - rationale: one line tying the four scores together.

If the topics do NOT form a coherent, marketable audience, set is_coherent=false \
rather than inventing a rationale. Prefer refusal over hallucination.

CALIBRATION ANCHORS (score against these):

Anchor A — derives to HIGH (premium live event; a viewing crowd can still be high):
  "2026 World Cup Fanatics" — [2026 FIFA World Cup 4.2M 8.1x, Kylian Mbappe 1.1M \
5.3x, MetLife Stadium 890K 12.4x]
    purchase_intent: medium (primary behavior is watching; some buy jerseys/tickets)
    transaction_value: high (travel + tickets for the subset who buy)
    advertiser_demand: high (sportswear, beer, streaming, airlines, betting = 5+)
    timing_urgency: high (tournament live now; perishable window)
  -> score = 2*1 + 2*2 + 2 + 2 = 10 -> HIGH. High transaction_value + high \
advertiser_demand + high timing carry it despite only medium intent.
  brand_categories: ["sportswear and athletic footwear", "beer and beverage \
sponsors", "sports streaming platforms", "airline travel packages", \
"sports betting platforms"]

Anchor B — derives to MEDIUM (solid, time-bound, but moderate on the money signals):
  "Emerging-Athlete Followers" — [Jannik Sinner 1.19M 8.0x, Linda Noskova 539K \
9.7x, Jordan Walker 183K 50.9x]
    purchase_intent: medium (following careers; occasional merch/tickets)
    transaction_value: medium (merch, tickets, streaming = $20-500)
    advertiser_demand: medium (sportswear, streaming, betting = ~3)
    timing_urgency: high (live breakout moments)
  -> score = 2*1 + 2*1 + 1 + 2 = 7 -> MEDIUM. Real value, but not a broad, \
big-ticket commercial moment.
  brand_categories: ["sportswear and athletic footwear", "sports streaming \
services", "athlete merchandise and fan apparel", "sports nutrition brands"]

Anchor C — derives to LOW (passive, no purchase in the funnel):
  "History Deep-Divers" — [French Revolution 95K 2.1x, Reign of Terror 40K 2.5x, \
Louis XVI 38K 2.3x]
    purchase_intent: low (reading for general knowledge / school; no funnel)
    transaction_value: low (maybe a book or documentary; mostly free browsing)
    advertiser_demand: low (educational publishers, maybe a documentary streamer = 1-2)
    timing_urgency: low (no event driving it; not a monetizable moment)
  -> score = 0 -> LOW.
  brand_categories: ["educational streaming platforms", "nonfiction book publishers"]"""

SYNTHESIZE_USER = """\
Audience candidate — member topics with signal:
{members}

Score the four dimensions (A-D) with one-line justifications, then write the entry \
(name, description grounded in these numbers, brand_categories, rationale). Do NOT \
output an overall level — the system derives it. If it isn't a real marketable \
audience, set is_coherent=false."""


def format_topic_lines(pairs: list[tuple[str, str]]) -> str:
    """Format ``[(title, description)]`` as numbered ``title — description`` lines."""
    return "\n".join(
        f"{i}. {title} — {desc or '(no description)'}"
        for i, (title, desc) in enumerate(pairs, 1)
    )
