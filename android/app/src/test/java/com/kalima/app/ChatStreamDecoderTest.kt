package com.kalima.app

import com.kalima.app.data.network.ChatStreamDecoder
import com.kalima.app.data.network.SseFrame
import com.kalima.app.domain.ChatEvent
import com.kalima.app.domain.ChatStage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ChatStreamDecoderTest {

    private val decoder = ChatStreamDecoder()

    @Test
    fun decodesStatusAndSessionId() {
        val event = decoder.decode(
            SseFrame(data = """{"type":"status","stage":"retrieving","session_id":"demo-1"}"""),
        )
        assertTrue(event is ChatEvent.Status)
        val status = event as ChatEvent.Status
        assertEquals(ChatStage.RETRIEVING, status.stage)
        assertEquals("demo-1", status.sessionId)
    }

    @Test
    fun decodesTextDelta() {
        val event = decoder.decode(
            SseFrame(data = """{"type":"text","delta":"أنا معاك. "}"""),
        )
        assertEquals(ChatEvent.Text("أنا معاك. "), event)
    }

    @Test
    fun decodesMetadataWithVersesCommentariesAndSermons() {
        val event = decoder.decode(SseFrame(data = METADATA_JSON))
        assertTrue(event is ChatEvent.Metadata)
        val payload = (event as ChatEvent.Metadata).payload

        assertEquals("retrieve", payload.decision)
        assertEquals("anxiety", payload.state.primaryEmotion)
        assertTrue(!payload.meta.degraded)
        assertEquals("gemini-2.5-flash", payload.meta.model)
        assertEquals(431.0, payload.meta.timings.firstTokenMs ?: 0.0, 0.01)

        assertEquals(1, payload.verses.size)
        val verse = payload.verses.first()
        assertEquals("MAT-11-28", verse.id)
        assertEquals("متى", verse.bookNameAr)
        assertEquals(VERSE_TEXT, verse.textDiacritized)
        assertTrue(verse.cited)
        assertEquals(1, verse.commentaries.size)
        assertEquals("أبونا تادرس يعقوب ملطي", verse.commentaries.first().father)

        assertEquals(1, payload.sermons.size)
        val sermon = payload.sermons.first()
        assertEquals(123, sermon.chunkId)
        assertEquals(754.0, sermon.startSec, 0.01)
        assertEquals("https://pub-example.r2.dev/sermons/abc.opus", sermon.audioUrl)

        assertTrue(payload.safety.addendumApplied)
        assertEquals("elevated", payload.safety.crisisLevel)
    }

    @Test
    fun decodesServerError() {
        val event = decoder.decode(
            SseFrame(
                data = """{"type":"error","code":"timeout","retryable":true,"message_ar":"حاول تاني"}""",
            ),
        )
        assertEquals(ChatEvent.ServerError("timeout", "حاول تاني", true), event)
    }

    @Test
    fun ignoresMalformedAndUnknownFrames() {
        assertNull(decoder.decode(SseFrame(data = "not json")))
        assertNull(decoder.decode(SseFrame(data = """{"type":"future-event"}""")))
        assertNull(decoder.decode(SseFrame(data = "{}")))
    }

    @Test
    fun ignoresUnknownJsonFields() {
        val event = decoder.decode(
            SseFrame(
                data = """{"type":"text","delta":"x","future_field":{"a":1},"another":[1,2]}""",
            ),
        )
        assertEquals(ChatEvent.Text("x"), event)
    }

    @Test
    fun decodesYouTubeFallbackSermonWithoutAudio() {
        val event = decoder.decode(
            SseFrame(
                data = """{"type":"metadata","decision":"retrieve","sermons":[{"chunk_id":12,"sermon_id":3,"title":"عظة","audio_url":null,"start_sec":12.0,"end_sec":100.0,"transcript_excerpt":"","youtube_url":"https://www.youtube.com/watch?v=abc123XYZ&t=12s"}],"meta":{}}""",
            ),
        )
        val payload = (event as ChatEvent.Metadata).payload
        val sermon = payload.sermons.single()
        assertNull(sermon.audioUrl)
        assertEquals("https://www.youtube.com/watch?v=abc123XYZ&t=12s", sermon.youtubeUrl)
    }

    private companion object {
        const val VERSE_TEXT =
            "تَعَالَوْا إِلَيَّ يَا جَمِيعَ الْمُتْعَبِينَ وَالثَّقِيلِي الْأَحْمَالِ وَأَنَا أُرِيحُكُمْ"

        val METADATA_JSON = """
            {
              "type": "metadata",
              "decision": "retrieve",
              "state": {
                "emotions": [{"label": "anxiety", "prob": 0.87}],
                "needs": [{"label": "comfort", "prob": 0.74}],
                "primary_emotion": "anxiety",
                "crisis": {"level": "none", "hits": []},
                "is_broad": false,
                "source": "model"
              },
              "verses": [{
                "id": "MAT-11-28",
                "book_code": "MAT",
                "book_name_ar": "متى",
                "chapter": 11,
                "verse_num": 28,
                "text_diacritized": "$VERSE_TEXT",
                "score": 0.031,
                "cited": true,
                "commentaries": [{
                  "father": "أبونا تادرس يعقوب ملطي",
                  "source_book": "تفسير إنجيل متى",
                  "content": "الدعوة موجهة لكل من يحمل ثقلًا."
                }]
              }],
              "sermons": [{
                "chunk_id": 123,
                "sermon_id": 4,
                "title": "العظة على الجبل",
                "speaker": "أبونا بولس جورج",
                "audio_url": "https://pub-example.r2.dev/sermons/abc.opus",
                "start_sec": 754.0,
                "end_sec": 844.0,
                "transcript_excerpt": "الكلام عن ربنا القريب.",
                "emotion_tags": ["burnout"],
                "topic_tags": ["hope"],
                "score": 0.77
              }],
              "safety": {
                "crisis_level": "elevated",
                "addendum_applied": true,
                "addendum": "اتكلم مع أب اعترافك."
              },
              "meta": {
                "request_id": "rid-1",
                "session_id": "demo-1",
                "model": "gemini-2.5-flash",
                "emotion_source": "model",
                "degraded": false,
                "degraded_reasons": [],
                "dropped_placeholders": [],
                "timings": {
                  "classify_ms": 14.2,
                  "retrieve_ms": 210.5,
                  "first_token_ms": 431.0,
                  "total_ms": 2210.0
                }
              }
            }
        """.trimIndent()
    }
}
