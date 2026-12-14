package com.kalima.app.ui.journal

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
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.kalima.app.R
import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.domain.JournalEntry
import com.kalima.app.domain.JournalType
import com.kalima.app.ui.components.KalimaTopBar
import java.text.DateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun JournalScreen(
    viewModel: JournalViewModel,
    onOpenReader: (String) -> Unit,
    onPlaySermon: (SermonDto) -> Unit,
) {
    val entries by viewModel.entries.collectAsStateWithLifecycle()
    val filter by viewModel.filter.collectAsStateWithLifecycle()
    val snackbarHostState = remember { SnackbarHostState() }
    val dateFormat = remember { DateFormat.getDateInstance(DateFormat.MEDIUM, Locale("ar")) }

    LaunchedEffect(Unit) {
        viewModel.toasts.collect { message -> snackbarHostState.showSnackbar(message) }
    }

    val filtered = entries.filter { entry ->
        when (filter) {
            JournalFilter.ALL -> true
            JournalFilter.VERSE -> entry.type == JournalType.VERSE
            JournalFilter.COMMENTARY -> entry.type == JournalType.COMMENTARY
            JournalFilter.SERMON -> entry.type == JournalType.SERMON
        }
    }

    Scaffold(
        topBar = { KalimaTopBar(title = stringResource(R.string.journal_title)) },
        snackbarHost = { SnackbarHost(snackbarHostState) },
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
    ) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .fillMaxSize(),
        ) {
            LazyRow(
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                item {
                    FilterChip(
                        selected = filter == JournalFilter.ALL,
                        onClick = { viewModel.setFilter(JournalFilter.ALL) },
                        label = { Text(stringResource(R.string.journal_filter_all)) },
                    )
                }
                item {
                    FilterChip(
                        selected = filter == JournalFilter.VERSE,
                        onClick = { viewModel.setFilter(JournalFilter.VERSE) },
                        label = { Text(stringResource(R.string.journal_filter_verses)) },
                    )
                }
                item {
                    FilterChip(
                        selected = filter == JournalFilter.COMMENTARY,
                        onClick = { viewModel.setFilter(JournalFilter.COMMENTARY) },
                        label = { Text(stringResource(R.string.journal_filter_commentaries)) },
                    )
                }
                item {
                    FilterChip(
                        selected = filter == JournalFilter.SERMON,
                        onClick = { viewModel.setFilter(JournalFilter.SERMON) },
                        label = { Text(stringResource(R.string.journal_filter_sermons)) },
                    )
                }
            }

            if (filtered.isEmpty()) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .padding(24.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Icon(
                            painter = painterResource(R.drawable.ic_journal),
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(52.dp),
                        )
                        Spacer(Modifier.height(12.dp))
                        Text(
                            text = stringResource(R.string.journal_empty_title),
                            style = MaterialTheme.typography.titleMedium,
                        )
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = stringResource(R.string.journal_empty_body),
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            } else {
                LazyColumn(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    items(filtered, key = { it.id }) { entry ->
                        JournalEntryCard(
                            entry = entry,
                            dateLabel = dateFormat.format(Date(entry.createdAt)),
                            onOpenReader = onOpenReader,
                            onPlaySermon = onPlaySermon,
                            onDelete = { viewModel.delete(entry.id) },
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun JournalEntryCard(
    entry: JournalEntry,
    dateLabel: String,
    onOpenReader: (String) -> Unit,
    onPlaySermon: (SermonDto) -> Unit,
    onDelete: () -> Unit,
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = stringResource(
                        when (entry.type) {
                            JournalType.VERSE -> R.string.journal_type_verse
                            JournalType.COMMENTARY -> R.string.journal_type_commentary
                            JournalType.SERMON -> R.string.journal_type_sermon
                        },
                    ),
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.weight(1f),
                )
                Text(
                    text = dateLabel,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Text(
                text = entry.title,
                style = MaterialTheme.typography.titleMedium,
            )
            entry.secondary?.takeIf { it.isNotBlank() }?.let { secondary ->
                Text(
                    text = secondary,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Spacer(Modifier.height(4.dp))
            Text(
                text = entry.body,
                style = MaterialTheme.typography.bodyMedium,
                maxLines = 4,
                overflow = TextOverflow.Ellipsis,
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                when (entry.type) {
                    JournalType.VERSE, JournalType.COMMENTARY -> TextButton(
                        onClick = { entry.verse?.id?.let(onOpenReader) },
                    ) {
                        Text(stringResource(R.string.journal_open))
                    }

                    JournalType.SERMON -> TextButton(
                        onClick = { entry.sermon?.let(onPlaySermon) },
                    ) {
                        Text(stringResource(R.string.sermon_play))
                    }
                }
                Spacer(Modifier.weight(1f))
                IconButton(onClick = onDelete) {
                    Icon(
                        painter = painterResource(R.drawable.ic_delete),
                        contentDescription = stringResource(R.string.cd_delete),
                        modifier = Modifier.size(20.dp),
                    )
                }
            }
        }
    }
}

