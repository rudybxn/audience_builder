"""Tests for the deterministic noise filter (engine/filters.py, CLAUDE.md §5a)."""

from __future__ import annotations

import pytest

from engine.filters import filter_candidates, is_adult, is_noise


@pytest.mark.parametrize(
    "title",
    [
        "Special:Search",
        "Wikipedia:About",
        "Portal:Current_events",
        "Help:Contents",
        "Template:Citation",
        "Category:Living_people",
        "File:Example.jpg",
        "Draft:Something",
        "Talk:Solar_panel",
        "User:Someone",
    ],
)
def test_namespace_prefixes_dropped(title):
    assert is_noise(title) is True


@pytest.mark.parametrize("title", ["Main_Page", "-"])
def test_structural_exact_dropped(title):
    assert is_noise(title) is True


@pytest.mark.parametrize(
    "title", ["YouTube", "Google", "Cleopatra", "United_States", "Deaths_in_2025"]
)
def test_perennial_denylist_dropped(title):
    assert is_noise(title) is True


@pytest.mark.parametrize(
    "title", ["Pornhub_something", "Xvideos", "OnlyFans", "XXX", "Sex", "Masturbation"]
)
def test_adult_content_dropped(title):
    assert is_adult(title) is True
    assert is_noise(title) is True


@pytest.mark.parametrize(
    "title",
    [
        "XXXX_(beer)",              # a real beer brand
        "XXX_(Kendrick_Lamar_song)",
        "XXX_(film_series)",
        "XXX:_Return_of_Xander_Cage",
        "XXXTentacion",            # a musician
    ],
)
def test_adult_false_positives_kept(title):
    """The validated two-part rule must NOT kill legit titles containing 'xxx'."""
    assert is_adult(title) is False
    assert is_noise(title) is False


def test_disambiguation_marker_dropped():
    assert is_noise("Mercury_(disambiguation)") is True


@pytest.mark.parametrize("title", ["Solar_panel", "Jannik_Sinner", "Heat_pump", "Dhamaal_4"])
def test_normal_titles_kept(title):
    assert is_noise(title) is False


def test_filter_candidates_splits_and_preserves_views():
    pool = {
        "Solar_panel": 120_000,
        "Main_Page": 9_000_000,
        "Wikipedia:About": 500_000,
        "Jannik_Sinner": 1_187_619,
        "YouTube": 3_000_000,
    }
    survivors, dropped = filter_candidates(pool)

    assert survivors == {"Solar_panel": 120_000, "Jannik_Sinner": 1_187_619}
    assert set(dropped) == {"Main_Page", "Wikipedia:About", "YouTube"}
    # Views for survivors are carried through unchanged.
    assert survivors["Jannik_Sinner"] == 1_187_619
