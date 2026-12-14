package com.kalima.app

import android.content.Context
import androidx.room.Room
import androidx.test.core.app.ApplicationProvider
import com.kalima.app.data.local.KalimaDatabase
import com.kalima.app.data.network.KalimaApi
import com.kalima.app.data.network.KalimaJson
import com.kalima.app.data.network.dto.CommentaryDto
import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.data.network.dto.SermonListItemDto
import com.kalima.app.data.network.dto.VerseDto
import com.kalima.app.data.repository.BibleRepository
import com.kalima.app.data.repository.JournalRepository
import com.kalima.app.domain.ChatEvent
import com.kalima.app.domain.JournalType
import java.io.IOException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class RoomCacheTest {

    private lateinit var db: KalimaDatabase
    private val json = KalimaJson.default

    @Before
    fun setUp() {
        val context: Context = ApplicationProvider.getApplicationContext()
        db = Room.inMemoryDatabaseBuilder(context, KalimaDatabase::class.java)
            .allowMainThreadQueries()
            .build()
    }

    @After
    fun tearDown() {
        db.close()
    }

    @Test
    fun verseCacheServesAnOfflineCopy() = runBlocking {
        val api = FakeApi()
        val repository = BibleRepository(api, db.verseCacheDao(), json)

        val fresh = repository.getVerse("MAT-11-28").getOrThrow()
        assertFalse(fresh.fromCache)
        assertEquals(VERSE_TEXT, fresh.verse.textDiacritized)
        assertEquals(1, db.verseCacheDao().count())

        api.offline = true
        val cached = repository.getVerse("MAT-11-28", forceRefresh = true).getOrThrow()
        assertTrue(cached.fromCache)
        assertEquals(VERSE_TEXT, cached.verse.textDiacritized)
    }

    @Test
    fun journalStoresVersesCommentariesAndSermonMoments() = runBlocking {
        val journal = JournalRepository(db.journalDao(), json)
        val verse = sampleVerse()

        assertTrue(journal.saveVerse(verse).isSuccess)
        assertTrue(journal.saveCommentary(verse, verse.commentaries.first()).isSuccess)
        assertTrue(journal.saveSermonMoment(sampleSermon()).isSuccess)
        assertEquals(3, db.journalDao().count())

        val entries = journal.observeEntries().first()
        assertEquals(3, entries.size)
        assertEquals(
            setOf(JournalType.VERSE, JournalType.COMMENTARY, JournalType.SERMON),
            entries.map { it.type }.toSet(),
        )

        val verseEntry = entries.first { it.type == JournalType.VERSE }
        assertEquals("متى 11:28", verseEntry.title)
        assertNotNull(verseEntry.verse)

        val sermonEntry = entries.first { it.type == JournalType.SERMON }
        assertEquals(754.0, sermonEntry.sermon?.startSec ?: 0.0, 0.01)

        journal.delete(verseEntry.id)
        assertEquals(2, db.journalDao().count())
    }

    @Test
    fun recentCacheListsVisitedVerses() = runBlocking {
        val repository = BibleRepository(FakeApi(), db.verseCacheDao(), json)
        repository.getVerse("MAT-11-28")

        val recent = repository.observeRecent().first()
        assertEquals(1, recent.size)
        assertEquals("MAT-11-28", recent.single().verseId)
        assertEquals("متى 11:28", recent.single().title)
    }

    private class FakeApi : KalimaApi {
        var offline = false

        override fun streamChat(message: String, sessionId: String): Flow<ChatEvent> = emptyFlow()

        override suspend fun getVerse(verseId: String): VerseDto {
            if (offline) throw IOException("offline")
            return sampleVerse()
        }

        override suspend fun listSermons(
            emotion: String?,
            topic: String?,
            limit: Int,
        ): List<SermonListItemDto> = emptyList()
    }
}

private const val VERSE_TEXT =
    "تَعَالَوْا إِلَيَّ يَا جَمِيعَ الْمُتْعَبِينَ وَالثَّقِيلِي الْأَحْمَالِ وَأَنَا أُرِيحُكُمْ"

private fun sampleVerse() = VerseDto(
    id = "MAT-11-28",
    bookCode = "MAT",
    bookNameAr = "متى",
    chapter = 11,
    verseNum = 28,
    textDiacritized = VERSE_TEXT,
    commentaries = listOf(
        CommentaryDto(
            father = "أبونا تادرس يعقوب ملطي",
            sourceBook = "تفسير إنجيل متى",
            content = "الدعوة موجهة لكل من يحمل ثقلًا.",
        ),
    ),
)

private fun sampleSermon() = SermonDto(
    chunkId = 123,
    sermonId = 4,
    title = "العظة على الجبل",
    speaker = "أبونا بولس جورج",
    audioUrl = "https://pub-example.r2.dev/sermons/abc.opus",
    startSec = 754.0,
    endSec = 844.0,
    transcriptExcerpt = "الكلام عن ربنا القريب من المتعبين.",
    emotionTags = listOf("burnout"),
    topicTags = listOf("hope"),
)
