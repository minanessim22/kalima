package com.kalima.app.data.repository

import com.kalima.app.data.local.JournalDao
import com.kalima.app.data.local.JournalEntryEntity
import com.kalima.app.data.network.dto.CommentaryDto
import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.data.network.dto.VerseDto
import com.kalima.app.domain.JournalEntry
import com.kalima.app.domain.JournalType
import com.kalima.app.domain.formatClock
import com.kalima.app.domain.verseReference
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

/** Comfort Journal: saved verses, father commentaries and sermon moments (Room only). */
class JournalRepository(
    private val dao: JournalDao,
    private val json: Json,
) {
    fun observeEntries(): Flow<List<JournalEntry>> =
        dao.observeAll().map { rows -> rows.mapNotNull(::toEntry) }

    suspend fun saveVerse(verse: VerseDto): Result<Long> = runCatching {
        dao.insert(
            JournalEntryEntity(
                type = JournalType.VERSE.name,
                refId = verse.id,
                title = verseReference(verse),
                body = verse.textDiacritized,
                secondary = null,
                payloadJson = json.encodeToString(verse),
                createdAt = now(),
            ),
        )
    }

    suspend fun saveCommentary(verse: VerseDto, commentary: CommentaryDto): Result<Long> = runCatching {
        dao.insert(
            JournalEntryEntity(
                type = JournalType.COMMENTARY.name,
                refId = "${verse.id}|${commentary.father}",
                title = verseReference(verse),
                body = commentary.content,
                secondary = commentary.father,
                payloadJson = json.encodeToString(verse),
                createdAt = now(),
            ),
        )
    }

    suspend fun saveSermonMoment(sermon: SermonDto): Result<Long> = runCatching {
        dao.insert(
            JournalEntryEntity(
                type = JournalType.SERMON.name,
                refId = sermon.chunkId.toString(),
                title = sermon.title,
                body = sermon.transcriptExcerpt,
                secondary = listOfNotNull(sermon.speaker, formatClock(sermon.startSec))
                    .joinToString(" • "),
                payloadJson = json.encodeToString(sermon),
                createdAt = now(),
            ),
        )
    }

    suspend fun delete(id: Long): Result<Unit> = runCatching { dao.delete(id) }

    suspend fun count(): Int = dao.count()

    private fun toEntry(row: JournalEntryEntity): JournalEntry? = runCatching {
        val type = JournalType.valueOf(row.type)
        val verse = if (type == JournalType.VERSE || type == JournalType.COMMENTARY) {
            runCatching { json.decodeFromString<VerseDto>(row.payloadJson) }.getOrNull()
        } else {
            null
        }
        val sermon = if (type == JournalType.SERMON) {
            runCatching { json.decodeFromString<SermonDto>(row.payloadJson) }.getOrNull()
        } else {
            null
        }
        JournalEntry(
            id = row.id,
            type = type,
            title = row.title,
            body = row.body,
            secondary = row.secondary,
            payloadJson = row.payloadJson,
            createdAt = row.createdAt,
            verse = verse,
            sermon = sermon,
        )
    }.getOrNull()

    private fun now(): Long = System.currentTimeMillis()
}

