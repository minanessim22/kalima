package com.kalima.app.domain

import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.data.network.dto.SermonListItemDto

/** What tapping a sermon card should do. Pure so the routing can be unit-tested. */
sealed interface SermonAction {
    data class PlayAudio(val url: String, val startSec: Double) : SermonAction
    data class OpenYouTube(val url: String) : SermonAction
    data object Unavailable : SermonAction
}

private fun String?.asUrl(): String? = this?.trim()?.takeIf { it.isNotEmpty() }

fun isYouTubeUrl(url: String?): Boolean {
    val value = url?.trim()?.lowercase() ?: return false
    return value.contains("youtube.com") || value.contains("youtu.be")
}

/** Ensure a YouTube URL carries a timestamp; existing t= is preserved. */
fun withYouTubeTimestamp(url: String, startSec: Double): String {
    if (Regex("[?&]t=").containsMatchIn(url)) return url
    val separator = if (url.contains("?")) "&" else "?"
    return "$url${separator}t=${startSec.coerceAtLeast(0.0).toInt()}s"
}

/**
 * R2/plain audio plays in ExoPlayer. Missing audio or a YouTube link falls back
 * to opening YouTube at the chunk timestamp instead of invoking ExoPlayer.
 */
fun resolveSermonAction(audioUrl: String?, youtubeUrl: String?, startSec: Double = 0.0): SermonAction {
    val audio = audioUrl.asUrl()
    val youtube = youtubeUrl.asUrl()
    if (audio != null && !isYouTubeUrl(audio)) {
        return SermonAction.PlayAudio(audio, startSec)
    }
    val target = youtube?.let { withYouTubeTimestamp(it, startSec) }
        ?: audio?.let { withYouTubeTimestamp(it, startSec) }
    return if (target != null) SermonAction.OpenYouTube(target) else SermonAction.Unavailable
}

fun resolveSermonAction(sermon: SermonDto): SermonAction =
    resolveSermonAction(sermon.audioUrl, sermon.youtubeUrl, sermon.startSec)

fun resolveSermonAction(sermon: SermonListItemDto): SermonAction =
    resolveSermonAction(sermon.audioUrl, sermon.youtubeUrl, 0.0)
