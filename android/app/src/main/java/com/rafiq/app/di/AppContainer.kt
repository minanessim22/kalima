package com.rafiq.app.di

import android.content.Context
import com.rafiq.app.BuildConfig
import com.rafiq.app.data.SessionStore
import com.rafiq.app.data.local.RafiqDatabase
import com.rafiq.app.data.network.HttpRafiqApi
import com.rafiq.app.data.network.RafiqApi
import com.rafiq.app.data.network.RafiqJson
import com.rafiq.app.data.repository.BibleRepository
import com.rafiq.app.data.repository.ChatRepository
import com.rafiq.app.data.repository.JournalRepository
import com.rafiq.app.data.repository.SermonRepository
import com.rafiq.app.ui.player.PlaybackController
import java.util.concurrent.TimeUnit
import kotlinx.serialization.json.Json
import okhttp3.OkHttpClient

/** Manual DI (no Hilt/Dagger) to keep the APK small and the graph obvious. */
class AppContainer(context: Context) {

    private val appContext = context.applicationContext
    val json: Json = RafiqJson.default

    private val database: RafiqDatabase = RafiqDatabase.get(appContext)

    private val okHttpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(20, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .writeTimeout(20, TimeUnit.SECONDS)
        .retryOnConnectionFailure(true)
        .build()

    private val api: RafiqApi = HttpRafiqApi(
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

