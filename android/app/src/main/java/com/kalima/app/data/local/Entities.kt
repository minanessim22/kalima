package com.kalima.app.data.local

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "verse_cache")
data class CachedVerseEntity(
    @PrimaryKey val verseId: String,
    val title: String,
    val preview: String,
    val payloadJson: String,
    val cachedAt: Long,
)

@Entity(tableName = "journal_entries")
data class JournalEntryEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val type: String,
    val refId: String,
    val title: String,
    val body: String,
    val secondary: String?,
    val payloadJson: String,
    val createdAt: Long,
)

