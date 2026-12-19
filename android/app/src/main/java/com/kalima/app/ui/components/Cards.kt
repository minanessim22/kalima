package com.kalima.app.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.kalima.app.R
import com.kalima.app.data.network.dto.CommentaryDto
import com.kalima.app.data.network.dto.SafetyDto
import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.data.network.dto.VerseDto
import com.kalima.app.domain.crisisAddendum
import com.kalima.app.domain.featuredSermon
import com.kalima.app.domain.featuredVerse
import com.kalima.app.domain.formatClock
import com.kalima.app.domain.verseReference
import com.kalima.app.domain.withYouTubeTimestamp
import com.kalima.app.ui.player.launchYouTube
import com.kalima.app.ui.theme.KalimaDesign

/**
 * De-cluttered reference deck used inside an assistant message.
 *
 * Collapsed: one featured verse (or one sermon when there are no verses) and a
 * pill "عرض كل المراجع (X)". Expanded: calm horizontal carousels for every verse
 * and every sermon — never a vertical wall of cards.
 */
@Composable
fun ReferenceDeck(
    verses: List<VerseDto>,
    sermons: List<SermonDto>,
    onOpenReader: (String) -> Unit,
    onPlaySermon: (SermonDto) -> Unit,
    onSaveVerse: (VerseDto) -> Unit,
    onSaveCommentary: (VerseDto, CommentaryDto) -> Unit,
    onSaveSermon: (SermonDto) -> Unit,
    modifier: Modifier = Modifier,
) {
    if (verses.isEmpty() && sermons.isEmpty()) return
    val tokens = KalimaDesign.tokens
    val ref = tokens.reference
    val total = verses.size + sermons.size
    var expanded by rememberSaveable { mutableStateOf(false) }

    Column(
        modifier = modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(tokens.spacing.sm),
    ) {
        if (!expanded) {
            val featured = featuredVerse(verses)
            if (featured != null) {
                VerseCard(
                    verse = featured,
                    onOpenReader = onOpenReader,
                    onSaveVerse = { onSaveVerse(featured) },
                    onSaveCommentary = { commentary -> onSaveCommentary(featured, commentary) },
                    modifier = Modifier.fillMaxWidth(),
                )
            } else {
                val sermon = featuredSermon(sermons)!!
                SermonMomentCard(
                    sermon = sermon,
                    onPlay = onPlaySermon,
                    onSave = { onSaveSermon(sermon) },
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        } else {
            if (verses.isNotEmpty()) {
                ReferenceSectionLabel(stringResource(R.string.chat_refs_verses))
                LazyRow(
                    modifier = Modifier.fillMaxWidth(),
                    contentPadding = PaddingValues(horizontal = 2.dp),
                    horizontalArrangement = Arrangement.spacedBy(tokens.spacing.md),
                ) {
                    items(verses, key = { it.id }) { verse ->
                        VerseCard(
                            verse = verse,
                            onOpenReader = onOpenReader,
                            onSaveVerse = { onSaveVerse(verse) },
                            onSaveCommentary = { commentary -> onSaveCommentary(verse, commentary) },
                            modifier = Modifier.width(ref.carouselCardWidth),
                        )
                    }
                }
            }
            if (sermons.isNotEmpty()) {
                ReferenceSectionLabel(stringResource(R.string.chat_refs_sermons))
                LazyRow(
                    modifier = Modifier.fillMaxWidth(),
                    contentPadding = PaddingValues(horizontal = 2.dp),
                    horizontalArrangement = Arrangement.spacedBy(tokens.spacing.md),
                ) {
                    items(sermons, key = { it.chunkId }) { sermon ->
                        SermonMomentCard(
                            sermon = sermon,
                            onPlay = onPlaySermon,
                            onSave = { onSaveSermon(sermon) },
                            modifier = Modifier.width(ref.carouselCardWidth),
                        )
                    }
                }
            }
        }
        if (total > 1) {
            ReferenceTogglePill(
                expanded = expanded,
                total = total,
                onClick = { expanded = !expanded },
            )
        }
    }
}

@Composable
private fun ReferenceSectionLabel(text: String) {
    val tokens = KalimaDesign.tokens
    Row(
        modifier = Modifier.padding(top = tokens.spacing.xs, bottom = tokens.spacing.xxs),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(tokens.spacing.sm),
    ) {
        Surface(
            modifier = Modifier.size(6.dp),
            shape = CircleShape,
            color = MaterialTheme.colorScheme.secondary,
            content = {},
        )
        Text(
            text = text,
            style = MaterialTheme.typography.labelLarge,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun ReferenceTogglePill(expanded: Boolean, total: Int, onClick: () -> Unit) {
    val ref = KalimaDesign.tokens.reference
    Surface(
        onClick = onClick,
        modifier = Modifier.heightIn(min = 48.dp),
        shape = RoundedCornerShape(100.dp),
        color = ref.pillSurface,
        contentColor = ref.pillContent,
        border = BorderStroke(1.dp, ref.pillBorder),
        tonalElevation = 0.dp,
        shadowElevation = 0.dp,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 18.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = if (expanded) {
                    stringResource(R.string.chat_hide_refs)
                } else {
                    stringResource(R.string.chat_show_all_refs, total)
                },
                style = MaterialTheme.typography.labelLarge,
            )
            Icon(
                painter = painterResource(if (expanded) R.drawable.ic_expand_less else R.drawable.ic_expand_more),
                contentDescription = null,
                modifier = Modifier.size(20.dp),
            )
        }
    }
}

/**
 * Compact scripture card: warm reference badge, readable diacritized text,
 * bookmark action and an open-reader shortcut. Tapping the card toggles the
 * attributed commentaries (or opens the reader when there are none).
 */
@Composable
fun VerseCard(
    verse: VerseDto,
    onOpenReader: (String) -> Unit,
    onSaveVerse: () -> Unit,
    onSaveCommentary: (CommentaryDto) -> Unit,
    modifier: Modifier = Modifier,
) {
    val tokens = KalimaDesign.tokens
    val ref = tokens.reference
    val hasCommentaries = verse.commentaries.isNotEmpty()
    var expanded by rememberSaveable(verse.id) { mutableStateOf(false) }

    Card(
        onClick = {
            if (hasCommentaries) expanded = !expanded else onOpenReader(verse.id)
        },
        modifier = modifier,
        shape = ref.compactShape,
        colors = CardDefaults.cardColors(
            containerColor = ref.verseSurface,
            contentColor = MaterialTheme.colorScheme.onSurface,
        ),
        border = BorderStroke(1.dp, ref.verseBorder),
        elevation = CardDefaults.cardElevation(defaultElevation = 0.dp, pressedElevation = 1.dp),
    ) {
        Column(modifier = Modifier.padding(tokens.spacing.lg)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Surface(
                    modifier = Modifier.weight(1f, fill = false),
                    shape = RoundedCornerShape(100.dp),
                    color = ref.verseBadgeSurface,
                    contentColor = ref.verseBadgeContent,
                ) {
                    Text(
                        text = verseReference(verse),
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                        style = MaterialTheme.typography.labelLarge,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Spacer(Modifier.width(4.dp))
                IconButton(onClick = { onOpenReader(verse.id) }) {
                    Icon(
                        painter = painterResource(R.drawable.ic_search),
                        contentDescription = stringResource(R.string.verse_open),
                        tint = ref.verseAction,
                        modifier = Modifier.size(20.dp),
                    )
                }
                IconButton(onClick = onSaveVerse) {
                    Icon(
                        painter = painterResource(R.drawable.ic_bookmark),
                        contentDescription = stringResource(R.string.verse_save),
                        tint = ref.verseAction,
                        modifier = Modifier.size(21.dp),
                    )
                }
            }
            SelectionContainer {
                Text(
                    text = verse.textDiacritized,
                    modifier = Modifier.padding(top = 4.dp, bottom = if (hasCommentaries) 4.dp else 2.dp),
                    style = MaterialTheme.typography.bodyLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                )
            }
            if (hasCommentaries) {
                TextButton(
                    onClick = { expanded = !expanded },
                    contentPadding = PaddingValues(horizontal = 0.dp, vertical = 6.dp),
                ) {
                    Text(
                        text = stringResource(R.string.verse_commentaries, verse.commentaries.size),
                        style = MaterialTheme.typography.labelLarge,
                    )
                    Icon(
                        painter = painterResource(if (expanded) R.drawable.ic_expand_less else R.drawable.ic_expand_more),
                        contentDescription = stringResource(if (expanded) R.string.cd_collapse else R.string.cd_expand),
                        modifier = Modifier.size(20.dp),
                    )
                }
            }
            AnimatedVisibility(visible = expanded && hasCommentaries) {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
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
fun CommentaryRow(commentary: CommentaryDto, onSave: () -> Unit, modifier: Modifier = Modifier) {
    val tokens = KalimaDesign.tokens
    val ref = tokens.reference
    Surface(
        modifier = modifier.fillMaxWidth(),
        color = ref.commentarySurface,
        contentColor = MaterialTheme.colorScheme.onSurface,
        shape = RoundedCornerShape(16.dp),
    ) {
        Column(modifier = Modifier.padding(start = 14.dp, end = 6.dp, top = 12.dp, bottom = 12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = commentary.father,
                    style = MaterialTheme.typography.titleSmall,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.weight(1f),
                )
                IconButton(onClick = onSave) {
                    Icon(
                        painter = painterResource(R.drawable.ic_bookmark),
                        contentDescription = stringResource(R.string.commentary_save),
                        modifier = Modifier.size(19.dp),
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
            Text(
                text = commentary.content,
                modifier = Modifier.padding(top = 4.dp, end = 8.dp),
                style = MaterialTheme.typography.bodyMedium,
            )
        }
    }
}

/**
 * Compact timestamped sermon moment: two-line title, speaker, duration/timestamp
 * pill, clear bookmark and an accessible tonal play button.
 */
@Composable
fun SermonMomentCard(
    sermon: SermonDto,
    onPlay: (SermonDto) -> Unit,
    onSave: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val tokens = KalimaDesign.tokens
    val ref = tokens.reference
    val durationSec = (sermon.endSec - sermon.startSec).coerceAtLeast(0.0)
    val youtube = sermon.youtubeUrl?.trim()?.takeIf { it.isNotEmpty() }
    val context = LocalContext.current
    Card(
        modifier = modifier,
        shape = ref.compactShape,
        colors = CardDefaults.cardColors(
            containerColor = ref.sermonSurface,
            contentColor = MaterialTheme.colorScheme.onSurface,
        ),
        border = BorderStroke(1.dp, ref.sermonBorder),
        elevation = CardDefaults.cardElevation(defaultElevation = 0.dp),
    ) {
        Column(modifier = Modifier.padding(tokens.spacing.lg)) {
            Row(verticalAlignment = Alignment.Top) {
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
                            contentDescription = stringResource(R.string.sermon_play_at, formatClock(sermon.startSec)),
                            modifier = Modifier.size(22.dp),
                        )
                    }
                }
                Spacer(Modifier.width(tokens.spacing.md))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = sermon.title.ifBlank { stringResource(R.string.sermon_moment) },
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
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
                IconButton(onClick = onSave) {
                    Icon(
                        painter = painterResource(R.drawable.ic_bookmark),
                        contentDescription = stringResource(R.string.cd_save),
                        tint = MaterialTheme.colorScheme.secondary,
                        modifier = Modifier.size(20.dp),
                    )
                }
            }
            Row(
                modifier = Modifier.padding(top = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Surface(
                    shape = RoundedCornerShape(100.dp),
                    color = ref.sermonBadgeSurface,
                    contentColor = ref.sermonBadgeContent,
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_time),
                            contentDescription = null,
                            modifier = Modifier.size(15.dp),
                        )
                        Text(
                            text = buildString {
                                append(formatClock(sermon.startSec))
                                if (durationSec >= 1.0) {
                                    append(" · ")
                                    append(formatClock(durationSec))
                                }
                            },
                            style = MaterialTheme.typography.labelMedium,
                        )
                    }
                }
                if (youtube != null) {
                    TextButton(
                        onClick = {
                            launchYouTube(context, withYouTubeTimestamp(youtube, sermon.startSec))
                        },
                        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 4.dp),
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_youtube),
                            contentDescription = null,
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(Modifier.width(5.dp))
                        Text(
                            text = stringResource(R.string.sermon_watch_youtube),
                            style = MaterialTheme.typography.labelLarge,
                        )
                    }
                }
            }
        }
    }
}

/** Deterministic safety card; shown only when the backend applied the addendum. */
@Composable
fun CrisisCard(safety: SafetyDto, modifier: Modifier = Modifier) {
    val tokens = KalimaDesign.tokens
    val body = crisisAddendum(safety, stringResource(R.string.crisis_body_fallback))
    Card(
        modifier = modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.large,
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.errorContainer,
            contentColor = MaterialTheme.colorScheme.onErrorContainer,
        ),
        elevation = CardDefaults.cardElevation(defaultElevation = 0.dp),
    ) {
        Column(modifier = Modifier.padding(tokens.spacing.lg)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    painter = painterResource(R.drawable.ic_warning),
                    contentDescription = null,
                    modifier = Modifier.size(22.dp),
                )
                Spacer(Modifier.width(tokens.spacing.sm))
                Text(
                    text = stringResource(R.string.crisis_title),
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                )
            }
            SelectionContainer {
                Text(
                    text = body,
                    modifier = Modifier.padding(top = tokens.spacing.md),
                    style = MaterialTheme.typography.bodyLarge,
                )
            }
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
        textAlign = TextAlign.Start,
    )
}
