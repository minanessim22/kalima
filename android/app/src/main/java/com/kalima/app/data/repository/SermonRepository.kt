package com.kalima.app.data.repository

import com.kalima.app.data.network.KalimaApi
import com.kalima.app.data.network.dto.SermonListItemDto

class SermonRepository(private val api: KalimaApi) {
    suspend fun list(
        emotion: String? = null,
        topic: String? = null,
        limit: Int = 20,
    ): Result<List<SermonListItemDto>> = runCatching {
        api.listSermons(emotion = emotion, topic = topic, limit = limit)
    }
}

