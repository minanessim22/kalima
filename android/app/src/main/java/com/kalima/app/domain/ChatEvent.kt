package com.kalima.app.domain

import com.kalima.app.data.network.dto.MetadataPayload

enum class ChatStage { THINKING, RETRIEVING, UNKNOWN }

sealed interface ChatEvent {
    data class Status(val stage: ChatStage, val sessionId: String?) : ChatEvent
    data class Text(val delta: String) : ChatEvent
    data class Metadata(val payload: MetadataPayload) : ChatEvent
    data class ServerError(
        val code: String,
        val message: String?,
        val retryable: Boolean,
    ) : ChatEvent

    /** HF Space was asleep / a gateway error; the client is retrying. */
    data class Waking(val attempt: Int) : ChatEvent

    data class Failed(val message: String, val retryable: Boolean) : ChatEvent
}

