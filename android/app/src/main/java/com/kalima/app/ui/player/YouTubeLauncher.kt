package com.kalima.app.ui.player

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri

/** Open a timestamped YouTube URL in the YouTube app when present, else a browser. */
fun launchYouTube(context: Context, url: String): Boolean {
    val view = Intent(Intent.ACTION_VIEW, Uri.parse(url)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    val youtubeApp = Intent(view).setPackage("com.google.android.youtube")
    return try {
        context.startActivity(youtubeApp)
        true
    } catch (_: ActivityNotFoundException) {
        try {
            context.startActivity(view)
            true
        } catch (_: ActivityNotFoundException) {
            false
        }
    }
}
