package com.rafiq.app.data.repository

import com.rafiq.app.data.network.RafiqApi
import com.rafiq.app.domain.ChatEvent
import kotlinx.coroutines.flow.Flow

class ChatRepository(private val api: RafiqApi) {
    fun stream(message: String, sessionId: String): Flow<ChatEvent> =
        api.streamChat(message, sessionId)
}

