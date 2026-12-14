package com.kalima.app.data.local

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface VerseCacheDao {
    @Query("SELECT * FROM verse_cache WHERE verseId = :verseId LIMIT 1")
    suspend fun get(verseId: String): CachedVerseEntity?

    @Query("SELECT * FROM verse_cache ORDER BY cachedAt DESC LIMIT :limit")
    fun observeRecent(limit: Int = 20): Flow<List<CachedVerseEntity>>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun put(entity: CachedVerseEntity)

    @Query("DELETE FROM verse_cache WHERE cachedAt < :cutoff")
    suspend fun deleteOlderThan(cutoff: Long)

    @Query("SELECT COUNT(*) FROM verse_cache")
    suspend fun count(): Int
}

@Dao
interface JournalDao {
    @Query("SELECT * FROM journal_entries ORDER BY createdAt DESC")
    fun observeAll(): Flow<List<JournalEntryEntity>>

    @Insert
    suspend fun insert(entity: JournalEntryEntity): Long

    @Query("DELETE FROM journal_entries WHERE id = :id")
    suspend fun delete(id: Long)

    @Query("SELECT COUNT(*) FROM journal_entries")
    suspend fun count(): Int
}

