package com.rafiq.app.domain

import com.rafiq.app.data.network.dto.SermonDto
import com.rafiq.app.data.network.dto.VerseDto

enum class JournalType { VERSE, COMMENTARY, SERMON }

data class JournalEntry(
    val id: Long,
    val type: JournalType,
    val title: String,
    val body: String,
    val secondary: String?,
    val payloadJson: String,
    val createdAt: Long,
    val verse: VerseDto? = null,
    val sermon: SermonDto? = null,
)

