package com.kalima.app.domain

import com.kalima.app.data.network.dto.SafetyDto
import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.data.network.dto.VerseDto

/**
 * Backend reorders cited references first and marks them ``cited``; these helpers
 * keep the featured card aligned with what the assistant actually quoted.
 */
fun featuredVerse(verses: List<VerseDto>): VerseDto? =
    verses.firstOrNull { it.cited } ?: verses.firstOrNull()

fun featuredSermon(sermons: List<SermonDto>): SermonDto? =
    sermons.firstOrNull { it.cited } ?: sermons.firstOrNull()

/** Single crisis body: the backend addendum, rendered once in the red card. */
fun crisisAddendum(safety: SafetyDto, fallback: String): String =
    safety.addendum?.takeIf { it.isNotBlank() } ?: fallback
