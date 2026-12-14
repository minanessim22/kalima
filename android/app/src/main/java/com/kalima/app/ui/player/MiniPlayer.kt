package com.kalima.app.ui.player

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.kalima.app.R
import com.kalima.app.domain.formatClock
import com.kalima.app.ui.theme.KalimaDesign

/**
 * Media3 mini-player docked just above the bottom navigation. It enters gently
 * only while a sermon is active and uses the gold/olive component palette.
 */
@Composable
fun MiniPlayer(
    state: PlayerUiState,
    onToggle: () -> Unit,
    onClose: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val tokens = KalimaDesign.tokens
    val player = tokens.player
    val playingLabel = stringResource(R.string.player_playing)
    val loadingLabel = stringResource(R.string.player_loading)
    val pauseDescription = stringResource(R.string.player_pause)
    val resumeDescription = stringResource(R.string.player_resume)

    AnimatedVisibility(
        visible = state.isActive,
        modifier = modifier,
        enter = fadeIn(tween(tokens.motion.standardMs)) +
            expandVertically(tween(tokens.motion.standardMs)),
        exit = fadeOut(tween(tokens.motion.quickMs)) +
            shrinkVertically(tween(tokens.motion.quickMs)),
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 12.dp, end = 12.dp, top = 8.dp, bottom = 4.dp),
            shape = RoundedCornerShape(22.dp),
            color = player.container,
            contentColor = player.title,
            border = BorderStroke(1.dp, player.border),
            tonalElevation = 0.dp,
            shadowElevation = 4.dp,
        ) {
            Column {
                if (state.durationMs > 0L) {
                    val progress = (state.positionMs.toFloat() / state.durationMs.toFloat())
                        .coerceIn(0f, 1f)
                    LinearProgressIndicator(
                        progress = { progress },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(2.dp),
                        color = player.progress,
                        trackColor = player.progressTrack,
                    )
                }
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp, vertical = 7.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    FilledTonalIconButton(
                        onClick = onToggle,
                        modifier = Modifier.size(48.dp),
                        colors = IconButtonDefaults.filledTonalIconButtonColors(
                            containerColor = player.actionContainer,
                            contentColor = player.actionContent,
                        ),
                    ) {
                        if (state.isBuffering) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(20.dp),
                                strokeWidth = 2.dp,
                                color = player.actionContent,
                            )
                        } else {
                            Icon(
                                painter = painterResource(
                                    if (state.isPlaying) R.drawable.ic_pause else R.drawable.ic_play,
                                ),
                                contentDescription = if (state.isPlaying) pauseDescription else resumeDescription,
                            )
                        }
                    }
                    Column(modifier = Modifier.weight(1f).padding(horizontal = 10.dp)) {
                        Text(
                            text = state.title.ifBlank { playingLabel },
                            style = MaterialTheme.typography.titleSmall,
                            color = player.title,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = state.artist.orEmpty().ifBlank {
                                if (state.isBuffering) loadingLabel else playingLabel
                            },
                            style = MaterialTheme.typography.labelMedium,
                            color = player.meta,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    Text(
                        text = formatClock(state.positionMs / 1000.0),
                        style = MaterialTheme.typography.labelMedium,
                        color = player.meta,
                        modifier = Modifier.padding(horizontal = 4.dp),
                    )
                    IconButton(onClick = onClose) {
                        Icon(
                            painter = painterResource(R.drawable.ic_close),
                            contentDescription = stringResource(R.string.player_close),
                            tint = player.meta,
                            modifier = Modifier.size(20.dp),
                        )
                    }
                }
            }
        }
    }
}
