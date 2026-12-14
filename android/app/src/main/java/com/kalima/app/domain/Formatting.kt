package com.kalima.app.domain

import com.kalima.app.data.network.dto.SermonListItemDto
import com.kalima.app.data.network.dto.VerseDto
import java.util.Locale

private val VERSE_REFERENCE = Regex("^([A-Z0-9]{3})-([0-9]{1,3})-([0-9]{1,3})$")
private val DASHES = Regex("-+")

fun verseReference(verse: VerseDto): String = "${verse.bookNameAr} ${verse.chapter}:${verse.verseNum}"

fun sermonReference(sermon: SermonListItemDto): String = sermon.title

/** 754.0 -> "12:34" (used for sermon cards and journal moments). */
fun formatClock(seconds: Double): String {
    val total = seconds.coerceAtLeast(0.0).toInt()
    return String.format(Locale.US, "%d:%02d", total / 60, total % 60)
}

/** 1800 -> "30:00", 3700 -> "1:01:40". */
fun formatDuration(seconds: Int): String {
    val total = seconds.coerceAtLeast(0)
    val hours = total / 3600
    val minutes = (total % 3600) / 60
    val secs = total % 60
    return if (hours > 0) {
        String.format(Locale.US, "%d:%02d:%02d", hours, minutes, secs)
    } else {
        String.format(Locale.US, "%d:%02d", minutes, secs)
    }
}

/**
 * "mAT 11:28" / "MAT-11-28" / Arabic digits -> "MAT-11-28", or null if invalid.
 */
fun normalizeVerseReference(raw: String): String? {
    val western = buildString {
        raw.trim().forEach { character ->
            append(
                when (character) {
                    in '٠'..'٩' -> '0' + (character - '٠')
                    in '۰'..'۹' -> '0' + (character - '۰')
                    else -> character
                },
            )
        }
    }
    val cleaned = western.uppercase(Locale.US)
        .replace(':', '-')
        .replace(' ', '-')
        .replace('_', '-')
        .replace(DASHES, "-")
        .trim('-')
    val match = VERSE_REFERENCE.matchEntire(cleaned) ?: return null
    val chapter = match.groupValues[2].toIntOrNull() ?: return null
    val verse = match.groupValues[3].toIntOrNull() ?: return null
    if (chapter < 1 || verse < 1) return null
    return "${match.groupValues[1]}-$chapter-$verse"
}

