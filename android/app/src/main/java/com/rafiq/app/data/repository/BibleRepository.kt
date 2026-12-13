package com.rafiq.app.data.repository

import com.rafiq.app.data.local.CachedVerseEntity
import com.rafiq.app.data.local.VerseCacheDao
import com.rafiq.app.data.network.RafiqApi
import com.rafiq.app.data.network.dto.VerseDto
import com.rafiq.app.domain.verseReference
import kotlinx.coroutines.flow.Flow
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

data class VerseLoad(
    val verse: VerseDto,
    val fromCache: Boolean,
)

/**
 * Read-through cache: cache first for visited verses, network refresh on demand,
 * and the cached copy is served when the network fails.
 */
class BibleRepository(
    private val api: RafiqApi,
    private val verseDao: VerseCacheDao,
    private val json: Json,
) {
    fun observeRecent(limit: Int = 20): Flow<List<CachedVerseEntity>> =
        verseDao.observeRecent(limit)

    suspend fun getVerse(verseId: String, forceRefresh: Boolean = false): Result<VerseLoad> {
        val normalized = verseId.trim().uppercase()
        if (normalized.isBlank()) return Result.failure(IllegalArgumentException("empty verse id"))

        if (!forceRefresh) {
            cached(normalized)?.let { verse -> return Result.success(VerseLoad(verse, fromCache = true)) }
        }

        return runCatching {
            val verse = api.getVerse(normalized)
            cache(verse)
            VerseLoad(verse, fromCache = false)
        }.recoverCatching { error ->
            cached(normalized)?.let { verse ->
                VerseLoad(verse, fromCache = true)
            } ?: throw error
        }
    }

    suspend fun pruneCache(olderThanMillis: Long = DEFAULT_MAX_AGE_MILLIS) {
        verseDao.deleteOlderThan(System.currentTimeMillis() - olderThanMillis)
    }

    private suspend fun cached(verseId: String): VerseDto? {
        val entity = verseDao.get(verseId) ?: return null
        return runCatching { json.decodeFromString<VerseDto>(entity.payloadJson) }.getOrNull()
    }

    private suspend fun cache(verse: VerseDto) {
        val id = verse.id.ifBlank {
            "${verse.bookCode}-${verse.chapter}-${verse.verseNum}"
        }.uppercase()
        verseDao.put(
            CachedVerseEntity(
                verseId = id,
                title = verseReference(verse),
                preview = verse.textDiacritized.take(140),
                payloadJson = json.encodeToString(verse),
                cachedAt = System.currentTimeMillis(),
            ),
        )
    }

    companion object {
        const val DEFAULT_MAX_AGE_MILLIS: Long = 30L * 24 * 60 * 60 * 1000
    }
}

