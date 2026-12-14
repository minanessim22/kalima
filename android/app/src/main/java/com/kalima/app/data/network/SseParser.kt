package com.kalima.app.data.network

import okio.BufferedSource

/** One Server-Sent-Events frame. */
data class SseFrame(
    val event: String? = null,
    val data: String,
)

/**
 * Incremental SSE parser over an Okio [BufferedSource].
 *
 * Handles: comments (`: ping`), optional `event:` names, multi-line `data:`
 * fields, CRLF, and a trailing frame that is not followed by a blank line.
 * Malformed JSON is the decoder's problem; this class only assembles frames.
 */
class SseParser {

    fun parse(source: BufferedSource): Sequence<SseFrame> = sequence {
        val data = StringBuilder()
        var event: String? = null
        while (true) {
            val line = source.readUtf8Line() ?: break
            if (line.isEmpty()) {
                if (data.isNotEmpty()) {
                    yield(SseFrame(event = event, data = data.toString()))
                    data.setLength(0)
                }
                event = null
                continue
            }
            if (line.startsWith(":")) continue
            val colon = line.indexOf(':')
            val field = if (colon >= 0) line.substring(0, colon) else line
            var value = if (colon >= 0) line.substring(colon + 1) else ""
            if (value.startsWith(" ")) value = value.substring(1)
            when (field) {
                "data" -> {
                    if (data.isNotEmpty()) data.append('\n')
                    data.append(value)
                }
                "event" -> event = value
                else -> Unit
            }
        }
        if (data.isNotEmpty()) {
            yield(SseFrame(event = event, data = data.toString()))
        }
    }
}

