package com.kalima.app.data

import android.content.Context
import java.util.UUID

/** Persists the backend session id so a chat survives app restarts (server TTL applies). */
class SessionStore(context: Context) {
    private val prefs =
        context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    fun sessionId(): String {
        val existing = prefs.getString(KEY_SESSION, null)
        if (!existing.isNullOrBlank()) return existing
        val fresh = newId()
        save(fresh)
        return fresh
    }

    fun reset(): String {
        val fresh = newId()
        save(fresh)
        return fresh
    }

    private fun newId(): String = UUID.randomUUID().toString()

    private fun save(id: String) {
        prefs.edit().putString(KEY_SESSION, id).apply()
    }

    private companion object {
        const val PREFS = "kalima_prefs"
        const val KEY_SESSION = "session_id"
    }
}

