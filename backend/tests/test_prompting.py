"""Prompt tests: the LLM must never receive scripture/sermon text."""
from __future__ import annotations

from app.services.prompting import (
    BASE_SYSTEM,
    PromptBundle,
    build_prompt,
    build_query_text,
    detect_off_topic,
    sanitize_history_text,
)
from tests.fakes import VERSE_TEXT, make_retrieval, make_sermon, make_state, make_verse


def _bundle(*, decision="retrieve", verses=None, sermons=None, history=None,
            state=None) -> PromptBundle:
    retrieval = make_retrieval(
        verses=([make_verse()] if verses is None else verses),
        sermons=([make_sermon()] if sermons is None else sermons),
    )
    return build_prompt(
        decision=decision,
        message="أنا مدايق من الشغل ومش عارف أعمل إيه",
        history=history or [],
        state=state or make_state(),
        verses=retrieval.verses,
        sermons=retrieval.sermons,
        temperature=0.5,
        max_tokens=300,
    )


def test_retrieve_prompt_has_references_but_no_scripture_text():
    bundle = _bundle()
    combined = bundle.system + "\n" + bundle.user
    assert "[[VERSE:MAT-11-28]]" in combined
    assert "[[SERMON:7]]" in combined
    assert "متى 11:28" in combined
    assert VERSE_TEXT not in combined
    assert "lexicon" not in combined.lower()
    assert bundle.verse_ids == ("MAT-11-28",)
    assert bundle.sermon_ids == ("7",)


def test_retrieve_prompt_never_contains_any_verse_text():
    verses = [make_verse("PSA-23-1", text="الرَّبُّ رَاعِيَّ فَلَا يُعْوِزُنِي شَيْءٌ",
                         book_name="المزامير", chapter=23, verse_num=1)]
    bundle = _bundle(verses=verses, sermons=[])
    assert "الرَّبُّ رَاعِيَّ" not in bundle.system + bundle.user


def test_crisis_prompt_excludes_references():
    bundle = _bundle(decision="crisis", state=make_state(crisis="critical"))
    combined = bundle.system + bundle.user
    assert "[[VERSE:MAT-11-28]]" not in combined
    assert "[[SERMON:7]]" not in combined
    assert "MAT-11-28" not in combined
    assert "أمان" in bundle.system
    assert bundle.verse_ids == () and bundle.sermon_ids == ()


def test_probe_prompt_excludes_references():
    bundle = _bundle(decision="probe")
    assert "استكشاف" in bundle.system
    assert "MAT-11-28" not in bundle.system + bundle.user
    assert "[[VERSE:MAT-11-28]]" not in bundle.system + bundle.user
    assert bundle.verse_ids == ()


def test_history_is_sanitized_before_reaching_the_model():
    history = [
        {"role": "user", "text": "أنا مدايق"},
        {"role": "assistant", "text": f"قلت لك «{VERSE_TEXT}» وده [[VERSE:MAT-11-28]]"},
    ]
    bundle = _bundle(history=history)
    assert VERSE_TEXT not in bundle.user
    assert "[آية]" in bundle.user
    assert "[مرجع]" in bundle.user


def test_build_query_text_merges_recent_user_turns():
    history = [
        {"role": "user", "text": "أنا مدايق"},
        {"role": "assistant", "text": "إيه اللي حصل؟"},
        {"role": "user", "text": "من الشغل"},
    ]
    query = build_query_text("مش عارف أعمل إيه", history)
    assert "الشغل" in query
    assert "مش عارف" in query
    assert len(query) <= 400


def test_retrieve_prompt_without_references_allows_plain_comfort():
    bundle = _bundle(verses=[], sermons=[])
    assert "لا توجد آيات متاحة" in bundle.system
    assert bundle.verse_ids == () and bundle.sermon_ids == ()


def test_sanitize_history_text_truncates_and_collapses():
    cleaned = sanitize_history_text("كلام   كتير\n" * 300, limit=50)
    assert len(cleaned) <= 50
    assert "\n" not in cleaned
    assert "  " not in cleaned


def test_base_system_forbids_quoting():
    assert "[[VERSE:ID]]" in BASE_SYSTEM
    assert "ممنوع تمامًا" in BASE_SYSTEM


def test_detect_off_topic_flags_coding_sports_and_trivia():
    assert detect_off_topic("اكتبلي كود بايثون") is True
    assert detect_off_topic("مين هيكسب ماتش الكورة النهارده؟") is True
    assert detect_off_topic("عايز تعرف عاصمة فرنسا") is True
    assert detect_off_topic("ترجملي الجملة دي للانجليزي") is True


def test_detect_off_topic_keeps_pastoral_messages():
    assert detect_off_topic("أنا مدايق من الشغل ومش عارف أعمل إيه") is False
    assert detect_off_topic("غلطت كتير ومش هيسامحني") is False
    assert detect_off_topic("نفسي أحس إن ربنا قريب مني") is False
    assert detect_off_topic("عايز أعرف دوري في الحياة") is False  # دوري = role, not league
    assert detect_off_topic("") is False


def test_offtopic_prompt_excludes_references_and_mentions_role():
    bundle = _bundle(decision="offtopic")
    combined = bundle.system + "\n" + bundle.user
    assert "[[VERSE:MAT-11-28]]" not in combined
    assert "[[SERMON:7]]" not in combined
    assert "برة الدور" in bundle.system
    assert bundle.verse_ids == () and bundle.sermon_ids == ()
