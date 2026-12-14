package com.kalima.app.data.network

import com.kalima.app.data.network.dto.MetadataPayload
import com.kalima.app.domain.ChatEvent
import com.kalima.app.domain.ChatStage
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.decodeFromJsonElement
import kotlinx.serialization.json.jsonPrimitive

object KalimaJson {
    val default: Json = Json {
        ignoreUnknownKeys = true
        isLenient = true
        explicitNulls = false
        coerceInputValues = true
    }
}

/** Maps one SSE `data:` JSON object to a typed [ChatEvent]. */
class ChatStreamDecoder(private val json: Json = KalimaJson.default) {

    fun decode(frame: SseFrame): ChatEvent? {
        val element = runCatching { json.parseToJsonElement(frame.data) }.getOrNull() as? JsonObject
            ?: return null
        return when (val type = element["type"]?.jsonPrimitive?.contentOrNull) {
            "status" -> {
                val stage = when (element["stage"]?.jsonPrimitive?.contentOrNull?.lowercase()) {
                    "thinking" -> ChatStage.THINKING
                    "retrieving" -> ChatStage.RETRIEVING
                    else -> ChatStage.UNKNOWN
                }
                ChatEvent.Status(
                    stage = stage,
                    sessionId = element["session_id"]?.jsonPrimitive?.contentOrNull,
                )
            }

            "text" -> ChatEvent.Text(
                delta = element["delta"]?.jsonPrimitive?.contentOrNull.orEmpty(),
            )

            "metadata" -> runCatching {
                ChatEvent.Metadata(json.decodeFromJsonElement<MetadataPayload>(element))
            }.getOrNull()

            "error" -> ChatEvent.ServerError(
                code = element["code"]?.jsonPrimitive?.contentOrNull ?: "server_error",
                message = element["message_ar"]?.jsonPrimitive?.contentOrNull,
                retryable = element["retryable"]?.jsonPrimitive?.booleanOrNull ?: false,
            )

            else -> null
        }
    }
}
