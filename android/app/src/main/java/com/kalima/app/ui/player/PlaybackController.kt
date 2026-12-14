package com.kalima.app.ui.player

import android.content.ComponentName
import android.content.Context
import androidx.core.content.ContextCompat
import androidx.media3.common.MediaItem
import androidx.media3.common.MediaMetadata
import androidx.media3.common.PlaybackException
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.session.MediaController
import androidx.media3.session.SessionToken
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

data class PlayerUiState(
    val isActive: Boolean = false,
    val isPlaying: Boolean = false,
    val isBuffering: Boolean = false,
    val title: String = "",
    val artist: String? = null,
    val positionMs: Long = 0L,
    val durationMs: Long = 0L,
    val error: String? = null,
)

/**
 * Thin controller over the Media3 session. Playback starts at the exact sermon
 * chunk: `seekTo((startSec * 1000L).toLong())`.
 */
@androidx.annotation.OptIn(UnstableApi::class)
class PlaybackController(context: Context) {

    private val appContext = context.applicationContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val _state = MutableStateFlow(PlayerUiState())
    val state: StateFlow<PlayerUiState> = _state.asStateFlow()

    private var controller: MediaController? = null
    private var pendingPlay: (() -> Unit)? = null
    private var ticker: Job? = null

    private val controllerFuture: com.google.common.util.concurrent.ListenableFuture<MediaController> =
        MediaController.Builder(
            appContext,
            SessionToken(appContext, ComponentName(appContext, PlaybackService::class.java)),
        ).buildAsync()

    init {
        controllerFuture.addListener(
            {
                val mediaController = runCatching { controllerFuture.get() }.getOrNull()
                    ?: return@addListener
                controller = mediaController
                mediaController.addListener(object : Player.Listener {
                    override fun onIsPlayingChanged(isPlaying: Boolean) {
                        _state.update { it.copy(isPlaying = isPlaying) }
                    }

                    override fun onPlaybackStateChanged(playbackState: Int) {
                        _state.update {
                            it.copy(
                                isBuffering = playbackState == Player.STATE_BUFFERING,
                                isActive = playbackState != Player.STATE_IDLE &&
                                    mediaController.currentMediaItem != null,
                            )
                        }
                    }

                    override fun onPlayerError(error: PlaybackException) {
                        _state.update { it.copy(error = error.message) }
                    }

                    override fun onMediaMetadataChanged(mediaMetadata: MediaMetadata) {
                        _state.update {
                            it.copy(
                                title = mediaMetadata.title?.toString().orEmpty(),
                                artist = mediaMetadata.artist?.toString(),
                            )
                        }
                    }
                })
                pendingPlay?.invoke()
                pendingPlay = null
                ticker = scope.launch {
                    while (isActive) {
                        val active = controller ?: break
                        if (active.currentMediaItem != null) {
                            _state.update {
                                it.copy(
                                    positionMs = active.currentPosition.coerceAtLeast(0L),
                                    durationMs = active.duration.coerceAtLeast(0L),
                                    isActive = true,
                                )
                            }
                        }
                        delay(500)
                    }
                }
            },
            ContextCompat.getMainExecutor(appContext),
        )
    }

    fun playSermon(audioUrl: String, title: String, speaker: String?, startSec: Double) {
        val action: () -> Unit = {
            controller?.let { mediaController ->
                val metadata = MediaMetadata.Builder()
                    .setTitle(title)
                    .setArtist(speaker ?: "")
                    .build()
                val item = MediaItem.Builder()
                    .setUri(audioUrl)
                    .setMediaMetadata(metadata)
                    .build()
                mediaController.setMediaItem(item)
                mediaController.prepare()
                mediaController.seekTo((startSec * 1000L).toLong())
                mediaController.play()
                _state.update {
                    it.copy(
                        isActive = true,
                        isPlaying = true,
                        isBuffering = true,
                        title = title,
                        artist = speaker,
                        positionMs = (startSec * 1000L).toLong(),
                        durationMs = 0L,
                        error = null,
                    )
                }
            }
            Unit
        }
        if (controller == null) {
            pendingPlay = action
        } else {
            action()
        }
    }

    fun togglePlayPause() {
        val active = controller ?: return
        if (active.isPlaying) active.pause() else active.play()
    }

    fun close() {
        controller?.stop()
        controller?.clearMediaItems()
        _state.value = PlayerUiState()
    }

    fun release() {
        ticker?.cancel()
        runCatching { controllerFuture.get().release() }
        scope.cancel()
    }
}
