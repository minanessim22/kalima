package com.kalima.app.data.network

import com.kalima.app.data.network.dto.SermonListItemDto
import com.kalima.app.data.network.dto.VerseDto
import com.kalima.app.domain.ChatEvent
import java.io.IOException
import java.net.URLEncoder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response

interface KalimaApi {
    fun streamChat(message: String, sessionId: String): Flow<ChatEvent>
    suspend fun getVerse(verseId: String): VerseDto
    suspend fun listSermons(emotion: String?, topic: String?, limit: Int = 20): List<SermonListItemDto>
}

class ApiException(message: String, val statusCode: Int = 0) : IOException(message)

/**
 * OkHttp implementation. The SSE endpoint is a POST, so a plain streaming
 * response is used instead of EventSource (which is GET-only).
 *
 * HF Spaces free tier sleeps; a sleeping Space answers 502/503/504 or refuses
 * the connection. Those failures are surfaced as [ChatEvent.Waking] and retried
 * with a short backoff while the UI shows the "waking the server" state.
 */
class HttpKalimaApi(
    private val client: OkHttpClient,
    baseUrl: String,
    private val apiKey: String,
    private val json: Json = KalimaJson.default,
) : KalimaApi {

    private val root: String = baseUrl.trimEnd('/')
    private val decoder = ChatStreamDecoder(json)
    private val jsonMediaType = "application/json; charset=utf-8".toMediaType()

    private fun buildRequest(path: String, body: String? = null): Request {
        val builder = Request.Builder()
            .url("$root$path")
            .header("Accept", "application/json")
        if (apiKey.isNotBlank()) builder.header("X-API-Key", apiKey)
        if (body != null) builder.post(body.toRequestBody(jsonMediaType))
        return builder.build()
    }

    override fun streamChat(message: String, sessionId: String): Flow<ChatEvent> = flow {
        val payload = buildJsonObject {
            put("message", message)
            put("session_id", sessionId)
        }.toString()

        var attempt = 0
        var emittedAny = false

        while (true) {
            currentCoroutineContext().ensureActive()
            val call = client.newCall(
                buildRequest("/api/v1/chat/stream", payload)
                    .newBuilder()
                    .header("Accept", "text/event-stream")
                    .build(),
            )
            val cancelHandle = currentCoroutineContext()[Job]?.invokeOnCompletion { call.cancel() }

            try {
                val response: Response = try {
                    call.execute()
                } catch (error: IOException) {
                    if (!emittedAny && attempt < MAX_RETRIES) {
                        attempt += 1
                        emit(ChatEvent.Waking(attempt))
                        delay(backoffMillis(attempt))
                        continue
                    }
                    emit(ChatEvent.Failed(NO_CONNECTION_MESSAGE, retryable = true))
                    return@flow
                }

                try {
                    if (response.code != 200) {
                        val body = response.body?.string().orEmpty()
                        val retryable = response.code == 429 ||
                            response.code == 502 ||
                            response.code == 503 ||
                            response.code == 504 ||
                            response.code >= 500
                        if (retryable && attempt < MAX_RETRIES) {
                            attempt += 1
                            emit(ChatEvent.Waking(attempt))
                            delay(backoffMillis(attempt))
                            continue
                        }
                        emit(ChatEvent.Failed(messageForCode(response.code, body), retryable))
                        return@flow
                    }

                    val source = response.body?.source()
                    if (source == null) {
                        emit(ChatEvent.Failed(NO_CONNECTION_MESSAGE, retryable = true))
                        return@flow
                    }

                    var finished = false
                    for (frame in SseParser().parse(source)) {
                        currentCoroutineContext().ensureActive()
                        val event = decoder.decode(frame) ?: continue
                        emit(event)
                        when (event) {
                            is ChatEvent.Metadata, is ChatEvent.ServerError -> finished = true
                            is ChatEvent.Status, is ChatEvent.Text -> emittedAny = true
                            else -> Unit
                        }
                        if (finished) break
                    }
                    if (finished) return@flow

                    if (!emittedAny && attempt < MAX_RETRIES) {
                        attempt += 1
                        emit(ChatEvent.Waking(attempt))
                        delay(backoffMillis(attempt))
                        continue
                    }
                    emit(ChatEvent.Failed(STREAM_ENDED_MESSAGE, retryable = true))
                    return@flow
                } finally {
                    response.close()
                }
            } finally {
                cancelHandle?.dispose()
            }
        }
    }.flowOn(Dispatchers.IO)

    override suspend fun getVerse(verseId: String): VerseDto = withContext(Dispatchers.IO) {
        client.newCall(buildRequest("/api/v1/verses/$verseId")).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (response.code != 200) {
                throw ApiException(messageForCode(response.code, body), response.code)
            }
            json.decodeFromString<VerseDto>(body)
        }
    }

    override suspend fun listSermons(
        emotion: String?,
        topic: String?,
        limit: Int,
    ): List<SermonListItemDto> = withContext(Dispatchers.IO) {
        val query = buildList {
            add("limit=${limit.coerceIn(1, 100)}")
            if (!emotion.isNullOrBlank()) add("emotion=${urlEncode(emotion)}")
            if (!topic.isNullOrBlank()) add("topic=${urlEncode(topic)}")
        }.joinToString("&")
        client.newCall(buildRequest("/api/v1/sermons?$query")).execute().use { response ->
            val body = response.body?.string().orEmpty()
            if (response.code != 200) {
                throw ApiException(messageForCode(response.code, body), response.code)
            }
            json.decodeFromString<List<SermonListItemDto>>(body)
        }
    }

    private fun messageForCode(code: Int, body: String): String {
        parseErrorMessage(body)?.let { return it }
        return when (code) {
            401 -> "مفتاح الوصول غلط أو ناقص."
            422 -> "الطلب مش مظبوط. جرّب رسالة تانية."
            429 -> "بعثت رسائل كتير في وقت قصير، استنى دقيقة وجرّب تاني."
            502, 503, 504 -> "الخادم مش جاهز دلوقتي. جرّب تاني بعد شوية."
            else -> "حصلت مشكلة في الاتصال (HTTP $code). جرّب تاني."
        }
    }

    private fun parseErrorMessage(body: String): String? = runCatching {
        val obj = json.parseToJsonElement(body).jsonObject
        obj["message_ar"]?.jsonPrimitive?.contentOrNull
            ?: obj["detail"]?.jsonObject?.get("message_ar")?.jsonPrimitive?.contentOrNull
            ?: obj["detail"]?.jsonPrimitive?.contentOrNull
    }.getOrNull()

    private fun backoffMillis(attempt: Int): Long = (2_000L * attempt).coerceAtMost(10_000L)

    companion object {
        private const val MAX_RETRIES = 3
        private const val NO_CONNECTION_MESSAGE =
            "مش قادر أوصل للخادم. اتأكد من النت وجرّب تاني."
        private const val STREAM_ENDED_MESSAGE =
            "الرد اتقطع قبل ما يكمل. جرّب تاني."
    }
}

private fun urlEncode(value: String): String = URLEncoder.encode(value, "UTF-8")
