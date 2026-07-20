"""Wikimedia Pageviews API wrapper.

Responsibilities (CLAUDE.md §4):
  * one shared httpx client with the MANDATORY ``User-Agent``,
  * an on-disk JSON response cache (so demos are reproducible and we never
    strain the API — repeated runs hit disk, not the network),
  * three endpoints: daily top list, per-article baseline, project aggregate,
  * a helper that unions 7 daily top lists into a weekly candidate pool.

Requests are sequential/low-concurrency by design; this API blocks clients that
hammer it. Everything is cached to ``settings.cache_dir``.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import httpx

from config import get_settings

REST_BASE = "https://wikimedia.org/api/rest_v1/metrics"
# Wikipedia REST content API (used by enrich.py for short descriptions).
WIKI_REST_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary"


def _parse_date(d: str | date) -> date:
    if isinstance(d, date):
        return d
    return datetime.strptime(d, "%Y-%m-%d").date()


def _ymd(d: date) -> str:
    return d.strftime("%Y-%m-%d")


def _api_date(d: date) -> str:
    """Wikimedia path date format: YYYYMMDD (some endpoints accept /YYYY/MM/DD)."""
    return d.strftime("%Y%m%d")


class WikimediaClient:
    """Thin, cached wrapper around the Pageviews REST API."""

    def __init__(self, settings=None, session: Optional[httpx.Client] = None):
        self.settings = settings or get_settings()
        self.cache_dir = self.settings.ensure_cache_dir() / "wikimedia"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        headers = {
            "User-Agent": self.settings.wikimedia_user_agent,
            "Accept": "application/json",
        }
        self._own_session = session is None
        self._client = session or httpx.Client(
            headers=headers, timeout=self.settings.request_timeout
        )
        # Be polite between live requests (cache hits skip this). The per-article
        # endpoint rate-limits harder than the top-list, so keep a real gap.
        self._min_interval = self.settings.request_min_interval
        self._max_retries = self.settings.request_max_retries
        self._last_request_ts = 0.0

    # ---- lifecycle --------------------------------------------------------
    def close(self) -> None:
        if self._own_session:
            self._client.close()

    def __enter__(self) -> "WikimediaClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- cache ------------------------------------------------------------
    def _cache_path(self, url: str) -> Path:
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{key}.json"

    def _get_json(self, url: str, *, allow_404: bool = False) -> Optional[dict]:
        """GET with disk cache. Returns parsed JSON, or None on a cached/live 404.

        404s are cached too (as ``{"__status__": 404}``) because a missing
        per-article history is a normal, stable outcome we don't want to re-fetch.
        """
        cache_path = self._cache_path(url)
        if cache_path.exists():
            data = json.loads(cache_path.read_text())
            if isinstance(data, dict) and data.get("__status__") == 404:
                return None
            return data

        # Live fetch with a politeness throttle + retry/backoff on 429/5xx.
        # This API blocks clients that strain it, so back off rather than hammer.
        resp = None
        for attempt in range(self._max_retries + 1):
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)

            resp = self._client.get(url)
            self._last_request_ts = time.monotonic()

            if resp.status_code == 404 and allow_404:
                cache_path.write_text(json.dumps({"__status__": 404}))
                return None
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                # Honor Retry-After when present, else exponential backoff.
                retry_after = resp.headers.get("retry-after")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else min(2.0 * (2 ** attempt), 30.0)
                )
                time.sleep(delay)
                continue
            break

        resp.raise_for_status()
        data = resp.json()
        cache_path.write_text(json.dumps(data))
        return data

    # ---- endpoints --------------------------------------------------------
    def top_articles_for_day(self, day: str | date) -> list[dict]:
        """GET /pageviews/top/{project}/all-access/{YYYY}/{MM}/{DD}.

        Returns the raw ``items[0].articles`` list ([{article, views, rank}, ...]).
        NOTE: this is *most-viewed*, not *trending* — trending is velocity, which
        we compute ourselves in trending.py.
        """
        d = _parse_date(day)
        project = self.settings.wikimedia_project
        url = (
            f"{REST_BASE}/pageviews/top/{project}/all-access/"
            f"{d.year:04d}/{d.month:02d}/{d.day:02d}"
        )
        data = self._get_json(url, allow_404=True)
        if not data or not data.get("items"):
            return []
        return data["items"][0].get("articles", [])

    def weekly_top_union(self, week_end: str | date) -> dict[str, int]:
        """Union of the 7 daily top lists ending on ``week_end`` (inclusive).

        Returns ``{article_title: summed_week_views}``. Titles keep the API's
        underscore form (e.g. ``"Solar_panel"``).
        """
        end = _parse_date(week_end)
        totals: dict[str, int] = {}
        for offset in range(7):
            day = end - timedelta(days=offset)
            for row in self.top_articles_for_day(day):
                article = row.get("article")
                views = int(row.get("views", 0))
                if article is None:
                    continue
                totals[article] = totals.get(article, 0) + views
        return totals

    def per_article_daily(
        self, article: str, start: str | date, end: str | date, agent: str = "user"
    ) -> list[dict]:
        """GET /pageviews/per-article/.../{agent}/{article}/daily/{start}/{end}.

        Returns the raw ``items`` list ([{timestamp, views}, ...]); [] if the
        article has no recorded history in the window (a cached 404).
        """
        project = self.settings.wikimedia_project
        # Article must be URL-encoded; the API expects the underscore title form.
        encoded = urllib.parse.quote(article, safe="")
        s, e = _parse_date(start), _parse_date(end)
        url = (
            f"{REST_BASE}/pageviews/per-article/{project}/all-access/{agent}/"
            f"{encoded}/daily/{_api_date(s)}/{_api_date(e)}"
        )
        data = self._get_json(url, allow_404=True)
        if not data:
            return []
        return data.get("items", [])

    def baseline_weekly_mean(
        self, article: str, week_start: str | date, baseline_weeks: Optional[int] = None
    ) -> float:
        """Mean *weekly* views over the trailing baseline window before the target week.

        Fetches daily user-agent views for ``baseline_weeks`` ending the day
        before ``week_start``, then normalizes to a per-week mean.
        """
        n_weeks = baseline_weeks or self.settings.baseline_weeks
        start = _parse_date(week_start)
        baseline_end = start - timedelta(days=1)
        baseline_start = baseline_end - timedelta(days=n_weeks * 7 - 1)
        items = self.per_article_daily(article, baseline_start, baseline_end)
        total = sum(int(it.get("views", 0)) for it in items)
        # Normalize total baseline views to a weekly mean.
        return total / n_weeks if n_weeks else 0.0

    def aggregate_total(
        self, start: str | date, end: str | date, agent: str = "user"
    ) -> int:
        """GET /pageviews/aggregate/... — project total views in [start, end].

        Used as an optional denominator context for the size index.
        """
        project = self.settings.wikimedia_project
        s, e = _parse_date(start), _parse_date(end)
        url = (
            f"{REST_BASE}/pageviews/aggregate/{project}/all-access/{agent}/daily/"
            f"{_api_date(s)}/{_api_date(e)}"
        )
        data = self._get_json(url, allow_404=True)
        if not data:
            return 0
        return sum(int(it.get("views", 0)) for it in data.get("items", []))


def resolve_week_end(settings=None) -> date:
    """Pick the target week-end: pinned ``TARGET_WEEK_END`` or today - lag.

    The API lags ~1-2 days, so the default backs off ``closing_lag_days``.
    """
    settings = settings or get_settings()
    if settings.target_week_end:
        return _parse_date(settings.target_week_end)
    return date.today() - timedelta(days=settings.closing_lag_days)


if __name__ == "__main__":
    # Build-order step 1 smoke test: print real articles from one top-list fetch.
    s = get_settings()
    end = resolve_week_end(s)
    with WikimediaClient(s) as client:
        print(f"Top articles for {_ymd(end)} (project={s.wikimedia_project}):\n")
        rows = client.top_articles_for_day(end)
        for row in rows[:15]:
            print(f"  #{row['rank']:>4}  {row['views']:>10,}  {row['article']}")
        print(f"\nTotal articles returned: {len(rows)}")
