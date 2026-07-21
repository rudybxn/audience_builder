# Emerging Audience Trend Miner

Reads what the public is reading on Wikipedia this week, filters out
non-commercial noise, groups the rest into coherent **audience segments**, and
outputs a structured **Emerging Audience Portfolio** — each segment with a name,
a why-now description, a normalized size index, and a buying-power assessment.

> This README is written for a new developer taking the project over.

---

## Architecture & why (read this first)

Three separated concerns, on purpose:

| Layer | Folder | Responsibility | Deterministic? |
|---|---|---|---|
| **Engine** | `engine/` | Data source wrapper, noise filter, trending math, embeddings + clustering | ✅ fully deterministic |
| **Agent** | `agent/` | LLM judgment: commercial filter, merge-by-intent, naming/description, buying-power **scoring** + the API | LLM scores; code attributes |
| **Frontend** | `frontend/` | Streamlit dashboard; calls the API over HTTP, **holds no keys** | — |

**The deterministic-vs-LLM split is the core design rule.** Anything *countable*
— filtering, trending velocity, cluster grouping, the size index, and the
buying-power **level** — is plain code, so a pinned week reproduces identically.
The LLM is used **only** for judgment that code can't do well: "is this
commercially targetable?", "do these co-trending topics form one marketable
audience, and what's it called?", and *scoring* each audience on four buying-power
dimensions.

**Two things the LLM never decides — computed in code (see `agent/synthesize.py`):**
- **`size_index`** = an audience's share of total retained weekly views, 0–100.
- **buying-power `level`** = derived from the LLM's four dimension scores
  (purchase intent, transaction value, advertiser demand, timing urgency) by a
  fixed **weighted score**. Purchase intent and transaction value are the *hard*
  money signals (count **double**); advertiser demand and timing urgency are
  *soft* context (count once). With `high=2, medium=1, low=0`:

  ```
  score = 2·purchase_intent + 2·transaction_value + advertiser_demand + timing_urgency   # 0–12
  high = score ≥ 8   ·   low = score ≤ 3   ·   medium = otherwise
  ```

  This lets a **premium live/release audience** (high transaction value + high
  advertiser demand + high timing) reach `high` even at *medium* purchase intent
  — a viewing crowd can still be a top-tier ad opportunity (e.g. a World-Cup or
  film-premiere audience) — while a passive, low-spend, niche audience stays
  `low`. The model scores the dimensions (judgment); `derive_level()` sets the
  level (deterministic + auditable). The dashboard shows the four scores so the
  derivation is transparent.

**Data flow:**

```
top-list → filters → trending (hybrid velocity) → enrich → embed + cluster (base)
         → commercial filter (LLM) → merge (LLM, guarded loop) → synthesize (LLM)
         + size index & buying-power level (deterministic) → Portfolio → dashboard
```

**Why the `top` endpoint isn't enough:** Wikipedia's `top` endpoint returns
*most-viewed*, not *trending*. Trending is **velocity** — this week vs. a trailing
baseline — which we compute ourselves in `engine/trending.py`. That's the key
engineering-judgment point.

**Why agglomerative clustering (not k-means / HDBSCAN):**
- k-means needs `k`, forces every point into a cluster, assumes round blobs —
  wrong for unknown, noisy trending data.
- HDBSCAN's edge is native noise labeling, but our noise is already stripped
  upstream (velocity floor + namespace/adult filter + tiny-cluster drop), so that
  advantage is redundant — and it would add a UMAP dependency + nondeterminism
  that hurts a reproducible demo.
- Agglomerative gives determinism, zero extra deps (sklearn), **no `k`** (we cut
  the dendrogram with `distance_threshold`, so the segment count emerges), and an
  inspectable decision.

Clustering answers *"what co-trends"* (topics). The LLM lifts topics into
*audiences by shared consumer intent* — the psychographic leap embeddings alone
won't make (e.g. solar panels + heat pumps + e-bikes → "Eco-Home Modernizers").

---

## Setup

Requires **Python 3.11+** (use 3.11/3.12 for the demo — `sentence-transformers`
pulls in `torch`, which may lack wheels on the newest Python).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then edit .env
```

### The LLM API key (OpenRouter)

All LLM calls go through **[OpenRouter](https://openrouter.ai)** (an
OpenAI-compatible gateway), so any OpenRouter model works and the provider is
swappable in config alone.

1. Get a key at <https://openrouter.ai/keys>.
2. Put it in `.env` as `OPENROUTER_API_KEY=sk-or-...`.
3. Pick a small, cheap model via `LLM_MODEL` (default `anthropic/claude-haiku-4.5`;
   `openai/gpt-4o-mini` and `google/gemini-flash-1.5` also work).

**The key is read server-side only** (in `agent/`, via `config.py`). The frontend
talks to the backend over HTTP and never sees it.

### The mandatory Wikimedia User-Agent

The Pageviews API blocks clients that strain it and expects a real `User-Agent` on
**every** request. Set `WIKIMEDIA_USER_AGENT` in `.env` to identify your app + a
contact, in this format:

```
AudienceTrendMiner/1.0 (https://github.com/<user>/audience-trend-miner; <email>)
```

Every response is cached to `.cache/` so repeated runs (and the recorded demo) hit
disk, not the network.

---

## Running it

**1. Backend** (holds the key):

```bash
uvicorn agent.api:app --reload
# POST http://127.0.0.1:8000/portfolio   → full Portfolio JSON
# POST http://127.0.0.1:8000/trending    → raw deterministic trending list (no LLM)
# GET  http://127.0.0.1:8000/health
```

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/portfolio \
  -H 'content-type: application/json' \
  -d '{"week_end": "2026-07-17"}' | python -m json.tool
```

**2. Frontend** (no key):

```bash
streamlit run frontend/app.py
```

Raw trending list on the left, portfolio cards on the right.

### Reproducible demo

Pin a week so the pipeline is stable on camera: set `TARGET_WEEK_END=YYYY-MM-DD`
in `.env` (remember the API lags ~1–2 days). Keep `.cache/` populated so the demo
doesn't re-hit Wikimedia. Clustering is deterministic, so a pinned week reproduces
identically.

### Run each layer standalone (build order)

Each module has a `__main__` block that prints its stage — handy for tuning:

```bash
python -m engine.wikimedia_client     # 1. one top-list fetch prints real articles
python -m engine.trending             # 2. ranked trending survivors for the week
python -m engine.clustering           # 3. base topic clusters
python -m agent.commercial_filter     # 4. keep/drop commercial decisions
python -m agent.merge                 # 5a. guarded merge loop → audience groups
python -m agent.synthesize            # 5b. full synthesized portfolio
python -m eval.check_quality          # rubric self-test (no network)
```

---

## Tuning knobs (all in `config.py` / `.env`)

| Knob | What it does |
|---|---|
| `V_FLOOR` | Absolute weekly-view floor (volume gate). Higher = only bigger topics. |
| `R_MIN` | Spike ratio gate (this week ÷ baseline). Higher = only sharper spikes. |
| `BASELINE_WEEKS` | Trailing weeks used for the velocity baseline. |
| `NET_NEW_BASELINE_MAX` | Below this baseline a page is treated as net-new (routed to its own bucket, not ranked by an inflated ratio). |
| `TOP_N_CANDIDATES` | How many ranked survivors flow into clustering. |
| `DISTANCE_THRESHOLD` | Where the dendrogram is cut — controls cluster granularity (no `k`). |
| `MIN_CLUSTER_SIZE` | Clusters smaller than this are dropped as residual noise. |
| `MERGE_MAX_ITERS` / `MERGE_MIN_GROUPS` | Merge-loop iteration cap and the coherence floor that stops it collapsing into one blob. |
| `LLM_MODEL` | OpenRouter model slug. |

**Tuning pass = your eval evidence.** A saved before/after lives in
[`eval/tuning_evidence.md`](eval/tuning_evidence.md) — the naive most-viewed ranking
vs. the velocity-aware one the pipeline ships, for the pinned week. Regenerate it
(offline, from `.cache/`) with `python -m eval.gen_tuning_evidence`. To tune further,
run `python -m engine.trending` at a couple of `(V_FLOOR, R_MIN)` settings and
eyeball where the list turns commercially coherent.

---

## Noise & adult-content filtering (a data-driven decision)

`engine/filters.py` is deterministic (no LLM): it drops non-article namespaces
(`Special:`, `Wikipedia:`, `File:`, …), structural pages (`Main_Page`), a short
perennial denylist, and disambiguation pages (also caught via the summary
endpoint's `type` field in `enrich.py`).

Adult content is kept out with a **validated two-part rule**

---

## Evaluation

```bash
python -m eval.check_quality                    # rubric self-test (no network)
# Save a portfolio, then judge it (uses the LLM):
curl -s -X POST localhost:8000/portfolio -H 'content-type: application/json' \
  -d '{}' > portfolio.json
python -m eval.check_quality portfolio.json     # LLM-as-judge coherence scores
```

`eval/eval_set.json` holds hand-labeled good/bad segment anchors that anchor the
judge's 1–5 scale.

---

## Tests

Unit tests cover the engine and agent steps. They're **fully offline and
deterministic** — the network-bound trending stage runs against a fake client, and
every LLM step runs against a scripted stub, so no Wikimedia or OpenRouter calls
are made.

```bash
pip install -r requirements-dev.txt      # pytest (dev-only)
pytest -q
```

What's covered:
- **`engine/`** — noise filter (incl. the adult false-positive cases), trending
  gates + net-new routing + scoring (fake client), clustering (real local
  embeddings: tiny-cluster drop, determinism, semantic grouping).
- **`agent/`** — commercial filter default-keep safety net, the merge loop's four
  guards (monotonic progress, coherence floor, valid-merge reduction,
  order-independent state hash), and synthesize's deterministic `size_index` +
  code-derived buying-power `level`, plus the drop-incoherent refusal path.

---


## Deployment — concept for a new team member (not yet built)

Live hosting was out of scope (see Non-goals), but the design is deploy-ready and
the path is short. The key idea: **the two-layer split maps onto two containers**, so
the security boundary becomes physical — the key-holding backend and the key-free
frontend are separate images on one network.

```
┌─────────────┐   HTTP (API_URL=http://backend:8000)   ┌──────────────┐
│  frontend   │ ─────────────────────────────────────► │   backend    │
│  Streamlit  │        (no key ever crosses here)       │   FastAPI    │
│  ~150 MB    │ ◄───────────────────────────────────── │  + torch/ST  │
│  no key     │            Portfolio JSON               │  ~1.5 GB     │
└─────────────┘                                         └──────┬───────┘
                                          OPENROUTER_API_KEY ───┘  (runtime env)
                                          + .cache/ volume
```

**The one real gotcha: `torch` / `sentence-transformers`.** It dominates image size
and cold-start, and only the **backend** needs it (`engine/clustering.py` is the sole
consumer; the frontend imports just `requests` + `streamlit`). Three moves make it
smooth:

1. **Split requirements** → `requirements-backend.txt` (torch, sklearn, langchain, …)
   and `requirements-frontend.txt` (streamlit, requests). Keeps the frontend image
   tiny and builds fast.
2. **CPU-only torch** → install with `--extra-index-url
   https://download.pytorch.org/whl/cpu` to avoid pulling ~2.5 GB of CUDA.
3. **Bake the embedding model into the backend image** at build time
   (`RUN python -c "from sentence_transformers import SentenceTransformer;
   SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"`) so there's no
   first-request download and no runtime HuggingFace dependency.

**Prep checklist (all cheap, none change how the app runs today):**

- [ ] `.dockerignore` excluding `.env`, `.cache/`, `.venv/`, `.git/`, `tests/`
- [ ] `requirements-backend.txt` / `requirements-frontend.txt`
- [ ] `Dockerfile.backend` (multi-stage, CPU torch, model baked) + `Dockerfile.frontend` (slim)
- [ ] `docker-compose.yml` wiring the two services, a `cache` volume, and a healthcheck on `/health`
- [ ] Secrets injected at **runtime only** (`OPENROUTER_API_KEY` via compose `environment` / a secret store) — never baked into an image

**Compose sketch:**

```yaml
services:
  backend:
    build: { context: ., dockerfile: Dockerfile.backend }
    environment:
      OPENROUTER_API_KEY: ${OPENROUTER_API_KEY}   # runtime only, never baked
      CACHE_DIR: /data/.cache
      TARGET_WEEK_END: ${TARGET_WEEK_END:-}
    volumes: ["cache:/data/.cache"]
    healthcheck:
      test: ["CMD", "python", "-c",
             "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
  frontend:
    build: { context: ., dockerfile: Dockerfile.frontend }
    environment: { API_URL: "http://backend:8000" }
    ports: ["8501:8501"]
    depends_on: { backend: { condition: service_healthy } }
volumes: { cache: {} }
```

**Why this is already easy:** the app is 12-factor — all config comes from env via
`pydantic-settings`, `frontend/app.py` already honors `API_URL`, and `/health`
already exists for a readiness probe. The `.cache/` volume persists the Wikimedia +
summary cache across restarts so you never re-hammer the API.

**Hosting options & the resource note a new dev needs:**

- **Single VM + `docker compose up`** — simplest real path.
- **Split PaaS** — backend on Cloud Run / Fly / Render, frontend on Streamlit
  Community Cloud or the same host.
- **⚠️ Memory:** the backend needs **~2 GB RAM** for torch + the model. This is the
  #1 thing that OOMs a naive deploy — size the instance accordingly.
- **Workers:** each `uvicorn` worker loads its own ~90 MB model copy; the pipeline is
  LLM-latency-bound, so 2 workers is plenty for a demo. Bump `--timeout-keep-alive`
  since `/portfolio` is slow (multiple LLM calls) and proxies default to ~60 s.

---

## Future work

Ordered roughly by value; none are required for the prototype.

**Agentic depth (LLM & tooling):**
- **Merge-loop repair step** — on a rejected proposal (no-op / cycle), feed the reason
  back to the model and let it re-propose within the iteration cap, instead of
  stopping. Turns the loop from "propose-or-halt" into genuine self-correction.


**Signal & coverage:**
- **More data sources** — blend Google Trends / news velocity with Wikipedia to
  cross-confirm a spike isn't a Wikipedia-only artifact.
- **Multi-language / multi-project** — the client already parameterizes `project`;
  generalize the filters/denylists per language.
- **Smarter net-new handling** — currently bucketed separately; score them once a
  short baseline accrues.

**Productionization:**
- **Scheduled weekly runs** — a cron/worker that builds each week's portfolio and
  stores it, so the dashboard reads precomputed results instead of running live.
- **Persistence** — swap the in-memory/file model for a small DB to keep a history of
  portfolios and diff week-over-week ("rising vs. fading" segments).
- **Observability** — log LLM latency/cost per run; alert on Wikimedia 429s.
- **Auth** on the dashboard if it's exposed beyond a demo.

---

## Non-goals

No hosting/deployment, no auth/accounts/database (in-memory + file cache),
no real-time streaming (batch per-week), English Wikipedia only.
```
