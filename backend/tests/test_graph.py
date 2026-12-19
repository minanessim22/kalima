"""LangGraph flow tests: branches, grounding, fallback, session memory, SSE events."""
from __future__ import annotations

import asyncio

from emotions import CRISIS_ADDENDUM

from app.services.sessions import SessionStore
from tests.fakes import (
    VERSE_TEXT,
    FakeLLM,
    collect_events,
    make_retrieval,
    make_services,
    make_sermon,
    make_state,
    make_verse,
    metadata_of,
    run_events,
    text_of,
)


def test_retrieve_flow_streams_grounded_metadata():
    services = make_services()
    events = run_events(services, "أنا مدايق من الشغل ومش عارف أعمل إيه")

    assert events[0]["type"] == "status"
    assert text_of(events)
    assert VERSE_TEXT in text_of(events)
    assert "12:34" in text_of(events)  # sermon timestamp resolved inline
    assert "[[" not in text_of(events)

    metadata = metadata_of(events)
    assert events[-1] == metadata
    assert metadata["type"] == "metadata"
    assert metadata["decision"] == "retrieve"
    assert len([event for event in events if event["type"] == "metadata"]) == 1

    verse = metadata["verses"][0]
    assert verse["id"] == "MAT-11-28"
    assert verse["text_diacritized"] == VERSE_TEXT
    assert verse["commentaries"][0]["father"].startswith("أبونا")
    assert metadata["sermons"][0]["start_sec"] == 754.0
    assert metadata["safety"] == {"crisis_level": "none", "addendum_applied": False,
                                  "addendum": None}
    assert metadata["meta"]["emotion_source"] == "model"
    assert metadata["meta"]["request_id"] == "test-request"
    assert metadata["meta"]["session_id"]
    assert services.retriever.calls and services.retriever.calls[0]["query"]


def test_broad_message_probes_without_retrieving():
    services = make_services(
        emotion_state=make_state(is_broad=True),
        llm=FakeLLM(deltas=["أنا سامعك. ", "إيه اللي تعبك أكتر؟"]),
    )
    events = run_events(services, "أنا مدايق")

    metadata = metadata_of(events)
    assert metadata["decision"] == "probe"
    assert metadata["verses"] == [] and metadata["sermons"] == []
    assert services.retriever.calls == []
    assert "إيه اللي تعبك" in text_of(events)


def test_crisis_flow_skips_retrieval_and_keeps_addendum_in_card_only():
    services = make_services(emotion_state=make_state(crisis="critical"))
    events = run_events(services, "مش عايز أعيش")

    metadata = metadata_of(events)
    assert metadata["decision"] == "crisis"
    assert metadata["verses"] == [] and metadata["sermons"] == []
    assert services.retriever.calls == []
    assert metadata["safety"]["addendum_applied"] is True
    assert metadata["safety"]["addendum"] == CRISIS_ADDENDUM
    # The deterministic warning is no longer streamed inside the regular bubble;
    # Android renders it once in the red crisis card from `safety.addendum`.
    assert CRISIS_ADDENDUM not in text_of(events)
    assert metadata["state"]["crisis"]["level"] == "critical"


def test_elevated_distress_also_uses_safety_path():
    services = make_services(emotion_state=make_state(crisis="elevated"))
    events = run_events(services, "مفيش أمل خلاص")
    metadata = metadata_of(events)
    assert metadata["decision"] == "crisis"
    assert metadata["safety"]["crisis_level"] == "elevated"
    assert metadata["safety"]["addendum_applied"] is True


def test_llm_failure_retries_then_falls_back_deterministically():
    llm = FakeLLM(error=RuntimeError("provider down"))
    services = make_services(llm=llm)
    events = run_events(services, "أنا مدايق من الشغل ومش عارف أعمل إيه")

    metadata = metadata_of(events)
    assert llm.calls == 2  # one retry before the deterministic fallback
    assert metadata["meta"]["degraded"] is True
    assert any(reason.startswith("llm_failed") for reason in metadata["meta"]["degraded_reasons"])
    assert "deterministic_fallback" in metadata["meta"]["degraded_reasons"]
    assert VERSE_TEXT in text_of(events)
    assert metadata["decision"] == "retrieve"


def test_unknown_placeholders_are_dropped_not_shown():
    llm = FakeLLM(deltas=["أنا معاك. ", "[[VERSE:MRK-99-99]]", " خد نفس."])
    services = make_services(llm=llm)
    events = run_events(services, "أنا مدايق من الشغل")
    metadata = metadata_of(events)

    assert "MRK" not in text_of(events)
    assert metadata["meta"]["dropped_placeholders"] == ["VERSE:MRK-99-99"]


def test_retrieval_failure_degrades_but_still_answers():
    services = make_services()
    services.retriever.error = RuntimeError("db down")
    events = run_events(services, "أنا مدايق من الشغل")

    metadata = metadata_of(events)
    assert metadata["meta"]["degraded"] is True
    assert any(reason.startswith("retrieval_failed") for reason in metadata["meta"]["degraded_reasons"])
    assert text_of(events)


def test_previous_probe_forces_retrieval_for_short_follow_up():
    sessions = SessionStore(ttl_sec=60, max_turns=8, max_sessions=100)
    asyncio.run(sessions.append("s1", role="user", text="أنا مدايق"))
    asyncio.run(sessions.append("s1", role="assistant", text="إيه اللي تعبك؟", mode="probe"))

    services = make_services(emotion_state=make_state(is_broad=True), sessions=sessions)
    events = run_events(services, "الشغل", session_id="s1")
    metadata = metadata_of(events)

    assert metadata["decision"] == "retrieve"
    assert len(services.retriever.calls) == 1


def test_session_memory_persists_user_and_assistant_turns():
    services = make_services()

    async def scenario():
        events = await collect_events(services, "أنا مدايق من الشغل", session_id="abc")
        return events, await services.sessions.history("abc")

    events, turns = asyncio.run(scenario())
    metadata = metadata_of(events)
    assert [turn.role for turn in turns] == ["user", "assistant"]
    assert turns[-1].mode == "retrieve"
    assert metadata["meta"]["session_id"] == "abc"


def test_metadata_contains_safety_copy_only_when_needed():
    services = make_services()
    events = run_events(services, "أنا مدايق من الشغل")
    metadata = metadata_of(events)
    assert metadata["safety"]["addendum"] is None
    assert metadata["safety"]["addendum_applied"] is False


def test_off_topic_short_circuits_retrieval():
    llm = FakeLLM(deltas=["أنا هنا عشان أسندك في مشاعرك، مش متخصص في الكود. احكيلي اللي على قلبك."])
    services = make_services(llm=llm)
    events = run_events(services, "اكتبلي كود بايثون")

    metadata = metadata_of(events)
    assert metadata["decision"] == "offtopic"
    assert metadata["verses"] == [] and metadata["sermons"] == []
    assert services.retriever.calls == []
    assert "[[" not in text_of(events)
    assert "كود" in text_of(events)


def test_cited_references_are_reordered_first():
    verses = [
        make_verse("MAT-11-28"),
        make_verse("PSA-23-1", book_name="المزامير", chapter=23, verse_num=1, text="الرب راعي فلا يعوزني شيء"),
        make_verse("JHN-3-16", book_name="يوحنا", chapter=3, verse_num=16, text="هكذا أحب الله العالم"),
    ]
    retrieval = make_retrieval(verses=verses, sermons=[make_sermon()])
    llm = FakeLLM(deltas=["أنت مش لوحدك. ", "[[VERSE:PSA-23-1]]", " خد نفس."])
    services = make_services(retrieval=retrieval, llm=llm)
    events = run_events(services, "أنا خايف")

    metadata = metadata_of(events)
    assert metadata["decision"] == "retrieve"
    ids = [verse["id"] for verse in metadata["verses"]]
    assert ids[0] == "PSA-23-1"
    assert metadata["verses"][0]["cited"] is True
    assert {verse["id"] for verse in metadata["verses"] if verse["cited"]} == {"PSA-23-1"}
