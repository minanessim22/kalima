package com.kalima.app.data.network.dto

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
data class EmotionScoreDto(
    val label: String = "",
    val prob: Double = 0.0,
)

@Serializable
data class CrisisHitDto(
    val phrase: String = "",
    val level: String = "",
)

@Serializable
data class CrisisDto(
    val level: String = "none",
    val hits: List<CrisisHitDto> = emptyList(),
)

@Serializable
data class DetectedStateDto(
    val emotions: List<EmotionScoreDto> = emptyList(),
    val needs: List<EmotionScoreDto> = emptyList(),
    @SerialName("primary_emotion") val primaryEmotion: String? = null,
    val crisis: CrisisDto = CrisisDto(),
    @SerialName("is_broad") val isBroad: Boolean = false,
    val source: String = "heuristic",
)

@Serializable
data class CommentaryDto(
    val father: String = "",
    @SerialName("source_book") val sourceBook: String? = null,
    val content: String = "",
)

@Serializable
data class VerseDto(
    val id: String = "",
    @SerialName("book_code") val bookCode: String = "",
    @SerialName("book_name_ar") val bookNameAr: String = "",
    val chapter: Int = 0,
    @SerialName("verse_num") val verseNum: Int = 0,
    @SerialName("text_diacritized") val textDiacritized: String = "",
    val score: Double? = null,
    val cited: Boolean = false,
    val commentaries: List<CommentaryDto> = emptyList(),
)

@Serializable
data class SermonDto(
    @SerialName("chunk_id") val chunkId: Long = 0,
    @SerialName("sermon_id") val sermonId: Long = 0,
    val title: String = "",
    val speaker: String? = null,
    @SerialName("audio_url") val audioUrl: String? = null,
    @SerialName("start_sec") val startSec: Double = 0.0,
    @SerialName("end_sec") val endSec: Double = 0.0,
    @SerialName("transcript_excerpt") val transcriptExcerpt: String = "",
    @SerialName("emotion_tags") val emotionTags: List<String> = emptyList(),
    @SerialName("topic_tags") val topicTags: List<String> = emptyList(),
    val score: Double? = null,
    val cited: Boolean = false,
    @SerialName("youtube_url") val youtubeUrl: String? = null,
)

@Serializable
data class SermonListItemDto(
    val id: Long = 0,
    val title: String = "",
    val speaker: String? = null,
    @SerialName("audio_url") val audioUrl: String? = null,
    @SerialName("duration_sec") val durationSec: Int = 0,
    @SerialName("source_url") val sourceUrl: String? = null,
    @SerialName("youtube_url") val youtubeUrl: String? = null,
)

@Serializable
data class SafetyDto(
    @SerialName("crisis_level") val crisisLevel: String = "none",
    @SerialName("addendum_applied") val addendumApplied: Boolean = false,
    val addendum: String? = null,
)

@Serializable
data class TimingsDto(
    @SerialName("classify_ms") val classifyMs: Double = 0.0,
    @SerialName("retrieve_ms") val retrieveMs: Double = 0.0,
    @SerialName("first_token_ms") val firstTokenMs: Double? = null,
    @SerialName("total_ms") val totalMs: Double = 0.0,
)

@Serializable
data class MetaDto(
    @SerialName("request_id") val requestId: String = "",
    @SerialName("session_id") val sessionId: String = "",
    val model: String? = null,
    @SerialName("emotion_source") val emotionSource: String = "heuristic",
    val degraded: Boolean = false,
    @SerialName("degraded_reasons") val degradedReasons: List<String> = emptyList(),
    @SerialName("dropped_placeholders") val droppedPlaceholders: List<String> = emptyList(),
    val timings: TimingsDto = TimingsDto(),
)

@Serializable
data class MetadataPayload(
    val decision: String = "retrieve",
    val state: DetectedStateDto = DetectedStateDto(),
    val verses: List<VerseDto> = emptyList(),
    val sermons: List<SermonDto> = emptyList(),
    val safety: SafetyDto = SafetyDto(),
    val meta: MetaDto = MetaDto(),
)
