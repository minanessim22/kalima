package com.rafiq.app.data.repository

import com.rafiq.app.data.network.RafiqApi
import com.rafiq.app.data.network.dto.SermonListItemDto

class SermonRepository(private val api: RafiqApi) {
    suspend fun list(
        emotion: String? = null,
        topic: String? = null,
        limit: Int = 20,
    ): Result<List<SermonListItemDto>> = runCatching {
        api.listSermons(emotion = emotion, topic = topic, limit = limit)
    }
}

