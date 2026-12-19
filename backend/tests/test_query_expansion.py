"""Query expansion tests: colloquial message -> Classical/Biblical pastoral themes."""
from __future__ import annotations

from app.services.query_expansion import DEFAULT_THEME, build_classical_query


def test_guilt_maps_to_mercy_and_forgiveness_theme():
    query = build_classical_query("غلطت كتير ومش هيسامحني", ["guilt"], ["comfort"])
    assert "رحمة الله" in query
    assert "غفرانه" in query
    assert "قبول الخاطئ" in query


def test_anxiety_maps_to_peace_theme():
    query = build_classical_query("عندي قلق من بكرة", ["anxiety"], ["reassurance"])
    assert "سلام الله" in query
    assert "طمأنينة" in query


def test_loneliness_maps_to_gods_presence():
    query = build_classical_query("لوحدي أوي", ["loneliness"])
    assert "معية الله" in query


def test_no_signal_uses_default_theme():
    query = build_classical_query("أنا تعبان", [], [])
    assert query == DEFAULT_THEME


def test_themes_are_deduplicated_and_short():
    query = build_classical_query("قلقان وندمان", ["anxiety", "guilt"], ["reassurance", "comfort"])
    # four distinct themes, no duplicates, still a single short query string
    parts = [p for p in query.split("، ") if p]
    assert len(parts) == len(set(parts))
    assert len(query) < 400

