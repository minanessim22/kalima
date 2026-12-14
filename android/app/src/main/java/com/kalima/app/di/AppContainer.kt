package com.kalima.app.di

import android.content.Context
import com.kalima.app.BuildConfig
import com.kalima.app.data.SessionStore
import com.kalima.app.data.local.KalimaDatabase
import com.kalima.app.data.network.HttpKalimaApi
import com.kalima.app.data.network.KalimaApi
import com.kalima.app.data.network.KalimaJson
import com.kalima.app.data.repository.BibleRepository
import com.kalima.app.data.repository.ChatRepository
import com.kalima.app.data.repository.JournalRepository
import com.kalima.app.data.repository.SermonRepository
import com.kalima.app.ui.player.PlaybackController
import java.util.concurrent.TimeUnit
import kotlinx.serialization.json.Json
import okhttp3.OkHttpClient

/** Manual DI (no Hilt/Dagger) to keep the APK small and the graph obvious. */
class AppContainer(context: Context) {

    private val appContext = context.applicationContext
    val json: Json = KalimaJson.default

    private val database: KalimaDatabase = KalimaDatabase.get(appContext)

    private val okHttpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(20, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .writeTimeout(20, TimeUnit.SECONDS)
        .retryOnConnectionFailure(true)
        .build()

    private val api: KalimaApi = HttpKalimaApi(
        client = okHttpClient,
        baseUrl = BuildConfig.BASE_URL,
        apiKey = BuildConfig.API_KEY,
        json = json,
    )

    val sessionStore = SessionStore(appContext)
    val chatRepository = ChatRepository(api)
    val bibleRepository = BibleRepository(api, database.verseCacheDao(), json)
    val sermonRepository = SermonRepository(api)
    val journalRepository = JournalRepository(database.journalDao(), json)
    val playbackController = PlaybackController(appContext)
}

