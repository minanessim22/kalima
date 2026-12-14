package com.kalima.app.data.repository

import com.kalima.app.data.network.KalimaApi
import com.kalima.app.domain.ChatEvent
import kotlinx.coroutines.flow.Flow

class ChatRepository(private val api: KalimaApi) {
    fun stream(message: String, sessionId: String): Flow<ChatEvent> =
        api.streamChat(message, sessionId)
}

