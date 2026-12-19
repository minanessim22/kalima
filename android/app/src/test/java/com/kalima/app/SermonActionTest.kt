package com.kalima.app

import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.data.network.dto.SermonListItemDto
import com.kalima.app.domain.SermonAction
import com.kalima.app.domain.resolveSermonAction
import com.kalima.app.domain.withYouTubeTimestamp
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SermonActionTest {

    @Test
    fun r2AudioPlaysDirectlyEvenWhenYouTubeExists() {
        val action = resolveSermonAction(
            audioUrl = "https://pub.r2.dev/sermons/a.opus",
            youtubeUrl = "https://www.youtube.com/watch?v=abc123XYZ&t=754s",
            startSec = 754.0,
        )
        assertEquals(SermonAction.PlayAudio("https://pub.r2.dev/sermons/a.opus", 754.0), action)
    }

    @Test
    fun missingAudioOpensYouTubeAtChunkTimestamp() {
        val action = resolveSermonAction(
            audioUrl = null,
            youtubeUrl = "https://www.youtube.com/watch?v=abc123XYZ&t=754s",
            startSec = 754.0,
        )
        assertEquals(SermonAction.OpenYouTube("https://www.youtube.com/watch?v=abc123XYZ&t=754s"), action)
    }

    @Test
    fun youtubeLinkInAudioUrlFallsBackToYouTubeNotExoPlayer() {
        val action = resolveSermonAction(
            audioUrl = "https://www.youtube.com/watch?v=abc123XYZ",
            youtubeUrl = null,
            startSec = 30.0,
        )
        assertEquals(SermonAction.OpenYouTube("https://www.youtube.com/watch?v=abc123XYZ&t=30s"), action)
    }

    @Test
    fun nothingAvailableIsUnavailable() {
        assertEquals(SermonAction.Unavailable, resolveSermonAction(null, null, 0.0))
        assertEquals(SermonAction.Unavailable, resolveSermonAction("   ", "", 0.0))
    }

    @Test
    fun existingTimestampIsPreservedAndMissingIsAdded() {
        assertEquals("https://www.youtube.com/watch?v=abc&t=100s",
            withYouTubeTimestamp("https://www.youtube.com/watch?v=abc&t=100s", 754.0))
        assertEquals("https://www.youtube.com/watch?v=abc&t=754s",
            withYouTubeTimestamp("https://www.youtube.com/watch?v=abc", 754.0))
    }

    @Test
    fun dtoAndListItemOverloadsRouteByContract() {
        val dto = SermonDto(chunkId = 9, audioUrl = null, startSec = 42.0,
            youtubeUrl = "https://www.youtube.com/watch?v=xyz12345&t=42s")
        assertTrue(resolveSermonAction(dto) is SermonAction.OpenYouTube)
        val item = SermonListItemDto(id = 2, audioUrl = null,
            youtubeUrl = "https://www.youtube.com/watch?v=abc123XYZ", durationSec = 120)
        assertEquals(SermonAction.OpenYouTube("https://www.youtube.com/watch?v=abc123XYZ&t=0s"),
            resolveSermonAction(item))
    }
}
