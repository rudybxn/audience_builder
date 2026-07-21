"""Streamlit dashboard (CLAUDE.md build step 7).

Two panels: the raw deterministic trending list on the left, the LLM-synthesized
Emerging Audience Portfolio (segment cards) on the right. It calls the backend
API over HTTP and holds NO keys — the OpenRouter key stays server-side.

Run the backend first:  uvicorn agent.api:app --reload
Then:                    streamlit run frontend/app.py
"""

from __future__ import annotations

import os
from datetime import date, timedelta

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Audience Trend Miner", layout="wide")
st.title("📈 Emerging Audience Trend Miner")
st.caption(
    "What the public is *suddenly* reading on Wikipedia this week, mined into "
    "marketable audience segments. Trending = velocity (computed), not just most-viewed."
)


@st.cache_data(ttl=300)
def _fetch_meta() -> dict:
    """Pull week + tuning defaults from the backend so controls match server config.

    Falls back to local guesses if the backend isn't reachable yet (so the
    sidebar still renders instead of erroring).
    """
    try:
        r = requests.get(f"{API_URL}/meta", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:  # noqa: BLE001
        latest = date.today() - timedelta(days=2)  # mirror CLOSING_LAG_DAYS default
        return {
            "default_week_end": latest.strftime("%Y-%m-%d"),
            "recent_week_ends": [
                (latest - timedelta(days=7 * i)).strftime("%Y-%m-%d") for i in range(8)
            ],
            "pinned_week_end": None,
            "defaults": {"v_floor": 50000, "r_min": 2.5, "distance_threshold": 0.55},
        }


meta = _fetch_meta()
_defaults = meta["defaults"]
_weeks = meta["recent_week_ends"]


def _week_label(d_str: str) -> str:
    idx = _weeks.index(d_str)
    if idx == 0:
        return f"{d_str}  ·  this week (latest)"
    return f"{d_str}  ·  {idx} week{'s' if idx > 1 else ''} ago"


# ---- Controls -------------------------------------------------------------
with st.sidebar:
    st.header("Run")

    week_end = st.selectbox(
        "Week to analyse",
        options=_weeks,
        index=0,  # defaults to "this week" (latest available)
        format_func=_week_label,
        help=(
            "Each option is a 7-day window ending on that date. The most recent "
            "is ~2 days behind today because the Wikimedia Pageviews API lags 1–2 "
            "days. Defaults to this week; pick an earlier one to look back."
        ),
    )
    if meta.get("pinned_week_end"):
        st.caption(f"⚠️ Server has TARGET_WEEK_END pinned to {meta['pinned_week_end']}.")

    with st.expander("⚙️ Advanced tuning"):
        st.caption(
            "These knobs steer the **deterministic** stages (trending detection + "
            "clustering) before the LLM ever runs. Leave the box unticked to use the "
            "server's tuned defaults."
        )
        override = st.checkbox("Override server defaults", value=False)

        v_floor = st.slider(
            "Volume floor — V_FLOOR",
            min_value=0, max_value=300_000,
            value=int(_defaults["v_floor"]), step=5_000,
            disabled=not override,
            help=(
                "Minimum total views (summed over the 7-day week) an article needs "
                "to be considered at all. This is the volume gate: raise it to keep "
                "only sizeable topics and cut small blips; lower it to let niche "
                f"spikes through. Server default {_defaults['v_floor']:,}."
            ),
        )
        r_min = st.slider(
            "Spike ratio — R_MIN",
            min_value=1.0, max_value=10.0,
            value=float(_defaults["r_min"]), step=0.5,
            disabled=not override,
            help=(
                "The velocity gate. Spike = this week's views ÷ the trailing 4-week "
                "average. R_MIN = 2.5 means a topic must be viewed at least 2.5× its "
                "normal level to count as *trending*. Higher = only sharp surges; "
                f"lower = gentler risers too. Server default {_defaults['r_min']}."
            ),
        )
        threshold = st.slider(
            "Cluster looseness — DISTANCE_THRESHOLD",
            min_value=0.30, max_value=1.00,
            value=float(_defaults["distance_threshold"]), step=0.05,
            disabled=not override,
            help=(
                "How loosely topics are grouped into one base cluster (the cosine-"
                "distance cut on the agglomerative dendrogram). Lower = tighter, more "
                "numerous, more literal clusters; higher = broader, fewer, looser "
                f"clusters. Server default {_defaults['distance_threshold']}."
            ),
        )

    st.caption(f"Backend: {API_URL}")


def _payload() -> dict:
    # Always send a concrete week (defaults to 'this week'); send tuning only if overriding.
    body: dict = {"week_end": week_end}
    if override:
        body["v_floor"] = int(v_floor)
        body["r_min"] = float(r_min)
        body["distance_threshold"] = float(threshold)
    return body


def _post(path: str, timeout: int) -> dict:
    resp = requests.post(f"{API_URL}{path}", json=_payload(), timeout=timeout)
    resp.raise_for_status()
    return resp.json()


col_left, col_right = st.columns([1, 1.3], gap="large")

# ---- Left: raw trending (deterministic, fast) -----------------------------
with col_left:
    st.subheader("Raw trending signal")
    if st.button("Load trending list", use_container_width=True):
        try:
            # A cold (uncached) week fetches many throttled baselines — allow time.
            with st.spinner("Fetching + scoring weekly velocity… (a new week can take a minute)"):
                data = _post("/trending", timeout=600)
            st.session_state["trending"] = data
        except Exception as exc:  # noqa: BLE001
            st.error(f"Trending request failed: {exc}")

    data = st.session_state.get("trending")
    if data:
        st.caption(
            f"Week {data['week_start']} → {data['week_end']} · "
            f"{data['considered']} survivors gated · "
            f"{data['dropped_by_filter']} dropped by noise filter"
        )
        rows = [
            {
                "topic": c["title"],
                "week views": f"{c['week_views']:,}",
                "spike ×": c["spike"],
                "score": c["score"],
            }
            for c in data["candidates"]
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True, height=520)
        # Note: the "Newly emerging" (net-new) bucket is rendered once, under the
        # portfolio panel on the right, to avoid showing the same list in both columns.

# ---- Right: portfolio (LLM pipeline) --------------------------------------
with col_right:
    st.subheader("Emerging Audience Portfolio")
    st.caption("Runs the full pipeline (embeddings + clustering + LLM merge/synthesize). Slower.")
    if st.button("Build portfolio", type="primary", use_container_width=True):
        try:
            with st.spinner("Mining audiences (this calls the LLM a few times)…"):
                pf = _post("/portfolio", timeout=600)
            st.session_state["portfolio"] = pf
            # The pipeline just ran (and cached) trending for this same week, so
            # refresh the left panel too — keeps the week/survivor text and the
            # topic list in sync with the portfolio. Cache-warm, so this is fast.
            try:
                st.session_state["trending"] = _post("/trending", timeout=600)
            except Exception:  # noqa: BLE001
                pass
        except Exception as exc:  # noqa: BLE001
            st.error(f"Portfolio request failed: {exc}")

    pf = st.session_state.get("portfolio")
    if pf:
        st.caption(f"Week {pf['week_start']} → {pf['week_end']} · {len(pf['segments'])} segments")
        _LEVEL_COLOR = {"high": "🟢", "medium": "🟡", "low": "🔴"}
        for seg in pf["segments"]:
            bp = seg["buying_power"]
            with st.container(border=True):
                top = st.columns([3, 1])
                top[0].markdown(f"### {seg['name']}")
                top[1].metric("Size index", f"{seg['size_index']}")
                st.write(seg["description"])
                st.markdown(
                    f"**Buying power:** {_LEVEL_COLOR.get(bp['level'], '')} {bp['level'].title()} — "
                    f"{bp['rationale']}"
                )
                dims = bp.get("dimensions")
                if dims:
                    st.caption(
                        f"↳ derived from — intent: **{dims['purchase_intent']}** · "
                        f"value: **{dims['transaction_value']}** · "
                        f"demand: **{dims['advertiser_demand']}** · "
                        f"timing: **{dims['timing_urgency']}**"
                    )
                st.markdown("**Brand categories:** " + ", ".join(bp["brand_categories"]))
                members = ", ".join(a.replace("_", " ") for a in seg["member_articles"])
                st.caption(f"Member topics: {members}")

        if pf.get("newly_emerging"):
            with st.expander(f"🌱 Newly emerging pages ({len(pf['newly_emerging'])})"):
                st.write(", ".join(a.replace("_", " ") for a in pf["newly_emerging"]))
