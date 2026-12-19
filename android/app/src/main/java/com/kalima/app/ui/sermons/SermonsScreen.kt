package com.kalima.app.ui.sermons

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.kalima.app.R
import com.kalima.app.data.network.dto.SermonListItemDto
import com.kalima.app.domain.Labels
import com.kalima.app.domain.formatDuration
import com.kalima.app.domain.withYouTubeTimestamp
import com.kalima.app.ui.components.KalimaTopBar
import com.kalima.app.ui.player.launchYouTube
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Surface
import com.kalima.app.ui.theme.KalimaDesign

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SermonsScreen(
    viewModel: SermonsViewModel,
    onPlay: (SermonListItemDto) -> Unit,
) {
    val state by viewModel.state.collectAsStateWithLifecycle()

    Scaffold(
        topBar = { KalimaTopBar(title = stringResource(R.string.sermons_title)) },
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
    ) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .fillMaxSize(),
        ) {
            Text(
                text = stringResource(R.string.sermons_mood),
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
            )
            LazyRow(
                contentPadding = PaddingValues(horizontal = 16.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                item {
                    FilterChip(
                        selected = state.selectedEmotion == null,
                        onClick = { viewModel.selectEmotion(null) },
                        label = { Text(stringResource(R.string.sermons_all)) },
                    )
                }
                items(Labels.emotions, key = { it.first }) { pair ->
                    FilterChip(
                        selected = state.selectedEmotion == pair.first,
                        onClick = { viewModel.selectEmotion(pair.first) },
                        label = { Text(pair.second) },
                    )
                }
            }

            Spacer(Modifier.height(8.dp))
            Text(
                text = stringResource(R.string.sermons_topic),
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
            )
            LazyRow(
                contentPadding = PaddingValues(horizontal = 16.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                item {
                    FilterChip(
                        selected = state.selectedTopic == null,
                        onClick = { viewModel.selectTopic(null) },
                        label = { Text(stringResource(R.string.sermons_all)) },
                    )
                }
                items(Labels.topics, key = { it.first }) { pair ->
                    FilterChip(
                        selected = state.selectedTopic == pair.first,
                        onClick = { viewModel.selectTopic(pair.first) },
                        label = { Text(pair.second) },
                    )
                }
            }

            Spacer(Modifier.height(8.dp))
            when {
                state.isLoading -> Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    contentAlignment = Alignment.Center,
                ) {
                    CircularProgressIndicator()
                }

                state.error != null -> Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .padding(24.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center,
                ) {
                    Text(
                        text = state.error.orEmpty(),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.error,
                    )
                    Spacer(Modifier.height(12.dp))
                    Button(onClick = viewModel::refresh) {
                        Text(stringResource(R.string.common_retry))
                    }
                }

                state.sermons.isEmpty() -> Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .padding(24.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = stringResource(R.string.sermons_empty),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }

                else -> LazyColumn(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    items(state.sermons, key = { it.id }) { sermon ->
                        SermonListItemCard(sermon = sermon, onPlay = onPlay)
                    }
                }
            }
        }
    }
}

@Composable
private fun SermonListItemCard(sermon: SermonListItemDto, onPlay: (SermonListItemDto) -> Unit) {
    val tokens = KalimaDesign.tokens
    val ref = tokens.reference
    val youtube = sermon.youtubeUrl?.trim()?.takeIf { it.isNotEmpty() }
    val context = LocalContext.current
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = ref.compactShape,
        colors = CardDefaults.cardColors(
            containerColor = ref.sermonSurface,
            contentColor = MaterialTheme.colorScheme.onSurface,
        ),
        border = BorderStroke(1.dp, ref.sermonBorder),
        elevation = CardDefaults.cardElevation(defaultElevation = 0.dp),
    ) {
        Row(
            modifier = Modifier.padding(tokens.spacing.lg),
            verticalAlignment = Alignment.Top,
        ) {
            Surface(
                onClick = { onPlay(sermon) },
                modifier = Modifier.size(48.dp),
                shape = CircleShape,
                color = ref.sermonActionSurface,
                contentColor = ref.sermonActionContent,
                tonalElevation = 0.dp,
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        painter = painterResource(R.drawable.ic_play),
                        contentDescription = stringResource(R.string.cd_play),
                        modifier = Modifier.size(22.dp),
                    )
                }
            }
            Spacer(Modifier.width(tokens.spacing.md))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = sermon.title.ifBlank { stringResource(R.string.sermons_title) },
                    style = MaterialTheme.typography.titleMedium,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
                sermon.speaker?.takeIf { it.isNotBlank() }?.let { speaker ->
                    Text(
                        text = speaker,
                        modifier = Modifier.padding(top = 2.dp),
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Surface(
                    modifier = Modifier.padding(top = tokens.spacing.sm),
                    shape = RoundedCornerShape(100.dp),
                    color = ref.sermonBadgeSurface,
                    contentColor = ref.sermonBadgeContent,
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_time),
                            contentDescription = null,
                            modifier = Modifier.size(15.dp),
                        )
                        Text(
                            text = formatDuration(sermon.durationSec),
                            style = MaterialTheme.typography.labelMedium,
                        )
                    }
                }
                if (youtube != null) {
                    TextButton(
                        onClick = { launchYouTube(context, withYouTubeTimestamp(youtube, 0.0)) },
                        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 4.dp),
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_youtube),
                            contentDescription = null,
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(Modifier.width(5.dp))
                        Text(
                            text = stringResource(R.string.sermon_watch_full_youtube),
                            style = MaterialTheme.typography.labelLarge,
                        )
                    }
                }
            }
        }
    }
}
