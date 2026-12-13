package com.rafiq.app.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.rafiq.app.R
import com.rafiq.app.data.network.dto.CommentaryDto
import com.rafiq.app.data.network.dto.SafetyDto
import com.rafiq.app.data.network.dto.SermonDto
import com.rafiq.app.data.network.dto.VerseDto
import com.rafiq.app.domain.formatClock
import com.rafiq.app.domain.verseReference

/** Verbatim verse card with expandable, attributed father commentaries. */
@Composable
fun VerseCard(
    verse: VerseDto,
    onOpenReader: (String) -> Unit,
    onSaveVerse: () -> Unit,
    onSaveCommentary: (CommentaryDto) -> Unit,
    modifier: Modifier = Modifier,
) {
    var expanded by rememberSaveable(verse.id) { mutableStateOf(false) }

    Card(modifier = modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    painter = painterResource(R.drawable.ic_bible),
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(20.dp),
                )
                Spacer(Modifier.width(8.dp))
                Text(
                    text = verseReference(verse),
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.weight(1f),
                )
                IconButton(onClick = { onOpenReader(verse.id) }) {
                    Icon(
                        painter = painterResource(R.drawable.ic_search),
                        contentDescription = stringResource(R.string.verse_open),
                        modifier = Modifier.size(20.dp),
                    )
                }
            }
            Spacer(Modifier.height(8.dp))
            SelectionContainer {
                Text(
                    text = verse.textDiacritized,
                    style = MaterialTheme.typography.bodyLarge,
                )
            }
            Spacer(Modifier.height(6.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = onSaveVerse) {
                    Icon(
                        painter = painterResource(R.drawable.ic_bookmark),
                        contentDescription = null,
                        modifier = Modifier.size(18.dp),
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(stringResource(R.string.verse_save))
                }
                if (verse.commentaries.isNotEmpty()) {
                    TextButton(onClick = { expanded = !expanded }) {
                        Text(
                            stringResource(R.string.verse_commentaries, verse.commentaries.size),
                        )
                        Icon(
                            painter = painterResource(
                                if (expanded) R.drawable.ic_expand_less else R.drawable.ic_expand_more,
                            ),
                            contentDescription = stringResource(
                                if (expanded) R.string.cd_collapse else R.string.cd_expand,
                            ),
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }
            }
            AnimatedVisibility(visible = expanded) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    verse.commentaries.forEach { commentary ->
                        CommentaryRow(
                            commentary = commentary,
                            onSave = { onSaveCommentary(commentary) },
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun CommentaryRow(commentary: CommentaryDto, onSave: () -> Unit) {
    Surface(
        color = MaterialTheme.colorScheme.surfaceVariant,
        shape = MaterialTheme.shapes.medium,
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = commentary.father,
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.weight(1f),
                )
                IconButton(onClick = onSave, modifier = Modifier.size(32.dp)) {
                    Icon(
                        painter = painterResource(R.drawable.ic_bookmark),
                        contentDescription = stringResource(R.string.commentary_save),
                        modifier = Modifier.size(18.dp),
                    )
                }
            }
            commentary.sourceBook?.takeIf { it.isNotBlank() }?.let { source ->
                Text(
                    text = stringResource(R.string.commentary_source, source),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Spacer(Modifier.height(4.dp))
            SelectionContainer {
                Text(
                    text = commentary.content,
                    style = MaterialTheme.typography.bodyMedium,
                )
            }
        }
    }
}

/** A timestamped sermon chunk from `metadata.sermons[]`, playable at `start_sec`. */
@Composable
fun SermonMomentCard(
    sermon: SermonDto,
    onPlay: (SermonDto) -> Unit,
    onSave: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Card(modifier = modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    painter = painterResource(R.drawable.ic_sermons),
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.secondary,
                    modifier = Modifier.size(22.dp),
                )
                Spacer(Modifier.width(8.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = sermon.title.ifBlank { stringResource(R.string.sermon_moment) },
                        style = MaterialTheme.typography.titleMedium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = listOfNotNull(sermon.speaker, formatClock(sermon.startSec))
                            .joinToString(" • "),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                FilledTonalIconButton(onClick = { onPlay(sermon) }) {
                    Icon(
                        painter = painterResource(R.drawable.ic_play),
                        contentDescription = stringResource(R.string.sermon_play_at, formatClock(sermon.startSec)),
                    )
                }
                IconButton(onClick = onSave) {
                    Icon(
                        painter = painterResource(R.drawable.ic_bookmark),
                        contentDescription = stringResource(R.string.cd_save),
                        modifier = Modifier.size(20.dp),
                    )
                }
            }
            if (sermon.transcriptExcerpt.isNotBlank()) {
                Spacer(Modifier.height(8.dp))
                Text(
                    text = "«${sermon.transcriptExcerpt}»",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

/** Deterministic safety card; shown only when the backend applied the addendum. */
@Composable
fun CrisisCard(safety: SafetyDto, modifier: Modifier = Modifier) {
    val body = safety.addendum?.takeIf { it.isNotBlank() }
        ?: stringResource(R.string.crisis_body_fallback)
    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.errorContainer,
            contentColor = MaterialTheme.colorScheme.onErrorContainer,
        ),
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    painter = painterResource(R.drawable.ic_warning),
                    contentDescription = null,
                    modifier = Modifier.size(22.dp),
                )
                Spacer(Modifier.width(8.dp))
                Text(
                    text = stringResource(R.string.crisis_title),
                    style = MaterialTheme.typography.titleMedium,
                )
            }
            Spacer(Modifier.height(10.dp))
            SelectionContainer {
                Text(text = body, style = MaterialTheme.typography.bodyLarge)
            }
            Spacer(Modifier.height(10.dp))
            Text(
                text = stringResource(R.string.crisis_help),
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(Modifier.height(6.dp))
            Text(
                text = stringResource(R.string.crisis_note),
                style = MaterialTheme.typography.bodySmall,
            )
        }
    }
}

@Composable
fun DegradedNote(modifier: Modifier = Modifier) {
    Text(
        text = stringResource(R.string.degraded_note),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = modifier.padding(horizontal = 4.dp),
    )
}

