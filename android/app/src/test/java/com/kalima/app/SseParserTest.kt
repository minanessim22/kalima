package com.kalima.app

import com.kalima.app.data.network.SseParser
import okio.Buffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SseParserTest {

    private fun frames(raw: String) =
        SseParser().parse(Buffer().writeUtf8(raw)).toList()

    @Test
    fun parsesConsecutiveDataFrames() {
        val parsed = frames(
            "data: {\"type\":\"status\",\"stage\":\"thinking\"}\n\n" +
                "data: {\"type\":\"text\",\"delta\":\"أه\"}\n\n",
        )
        assertEquals(2, parsed.size)
        assertEquals("{\"type\":\"status\",\"stage\":\"thinking\"}", parsed[0].data)
        assertEquals("{\"type\":\"text\",\"delta\":\"أه\"}", parsed[1].data)
    }

    @Test
    fun ignoresCommentsAndEventNames() {
        val parsed = frames(
            ": ping\n\n" +
                "event: message\n" +
                "data: {\"type\":\"text\",\"delta\":\"x\"}\n\n" +
                ": keep-alive\n\n",
        )
        assertEquals(1, parsed.size)
        assertEquals("message", parsed[0].event)
        assertEquals("{\"type\":\"text\",\"delta\":\"x\"}", parsed[0].data)
    }

    @Test
    fun joinsMultilineDataFields() {
        val parsed = frames("data: line1\ndata: line2\n\n")
        assertEquals(1, parsed.size)
        assertEquals("line1\nline2", parsed[0].data)
    }

    @Test
    fun handlesCrlfLineEndings() {
        val parsed = frames("data: {\"a\":1}\r\n\r\ndata: {\"b\":2}\r\n\r\n")
        assertEquals(2, parsed.size)
        assertEquals("{\"a\":1}", parsed[0].data)
        assertEquals("{\"b\":2}", parsed[1].data)
    }

    @Test
    fun yieldsTrailingFrameWithoutFinalBlankLine() {
        val parsed = frames("data: {\"type\":\"metadata\"}")
        assertEquals(1, parsed.size)
        assertEquals("{\"type\":\"metadata\"}", parsed[0].data)
    }

    @Test
    fun handlesEmptyStream() {
        assertTrue(frames("").isEmpty())
    }
}
