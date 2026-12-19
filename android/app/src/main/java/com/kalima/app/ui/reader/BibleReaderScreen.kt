package com.kalima.app.ui.reader

import androidx.compose.foundation.BorderStroke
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
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.ScrollableTabRow
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.kalima.app.R
import com.kalima.app.data.local.CachedVerseEntity
import com.kalima.app.data.network.dto.CommentaryDto
import com.kalima.app.data.network.dto.VerseDto
import com.kalima.app.domain.ArabicVerseParser
import com.kalima.app.domain.verseReference
import com.kalima.app.ui.components.CommentaryRow
import com.kalima.app.ui.components.KalimaTopBar
import com.kalima.app.ui.theme.KalimaDesign

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun BibleReaderScreen(
    viewModel: BibleReaderViewModel,
    initialVerseId: String?,
) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val recent by viewModel.recent.collectAsStateWithLifecycle()
    val snackbarHostState = remember { SnackbarHostState() }
    var selectedCommentary by rememberSaveable(state.verse?.id) { mutableStateOf(0) }

    LaunchedEffect(Unit) {
        viewModel.toasts.collect { message -> snackbarHostState.showSnackbar(message) }
    }
    LaunchedEffect(initialVerseId) {
        if (!initialVerseId.isNullOrBlank()) viewModel.load(initialVerseId)
    }

    Scaffold(
        topBar = { KalimaTopBar(title = stringResource(R.string.bible_title)) },
        snackbarHost = { SnackbarHost(snackbarHostState) },
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
    ) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .fillMaxSize(),
        ) {
            OutlinedTextField(
                value = state.query,
                onValueChange = viewModel::onQueryChange,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 8.dp),
                singleLine = true,
                placeholder = { Text(stringResource(R.string.bible_search_hint)) },
                trailingIcon = {
                    IconButton(onClick = viewModel::submitQuery) {
                        Icon(
                            painter = painterResource(R.drawable.ic_search),
                            contentDescription = stringResource(R.string.bible_search_action),
                        )
                    }
                },
                isError = state.inputError,
                supportingText = if (state.inputError) {
                    { Text(stringResource(R.string.bible_invalid_ref)) }
                } else {
                    null
                },
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                keyboardActions = KeyboardActions(onSearch = { viewModel.submitQuery() }),
            )
            QuickReferencePicker(
                onPick = viewModel::submitReference,
                modifier = Modifier.padding(horizontal = 16.dp),
            )
            Spacer(Modifier.height(6.dp))

            if (state.isLoading) {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            }

            val verse = state.verse
            when {
                verse != null -> VerseDetail(
                    modifier = Modifier.weight(1f),
                    verse = verse,
                    fromCache = state.fromCache,
                    selectedCommentary = selectedCommentary,
                    onSelectCommentary = { selectedCommentary = it },
                    onRefresh = viewModel::refresh,
                    onSaveVerse = viewModel::saveVerse,
                    onSaveCommentary = viewModel::saveCommentary,
                )

                state.isLoading -> Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    contentAlignment = Alignment.Center,
                ) {
                    CircularProgressIndicator()
                }

                else -> RecentOrEmpty(
                    modifier = Modifier.weight(1f),
                    recent = recent,
                    error = state.error,
                    onOpen = { verseId -> viewModel.load(verseId) },
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun QuickReferencePicker(onPick: (String) -> Unit, modifier: Modifier = Modifier) {
    val ref = KalimaDesign.tokens.reference
    Column(modifier = modifier.fillMaxWidth()) {
        Text(
            text = stringResource(R.string.bible_quick_title),
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Spacer(Modifier.height(4.dp))
        LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            items(ArabicVerseParser.quickPicks) { hint ->
                Surface(
                    onClick = { onPick(hint) },
                    modifier = Modifier.heightIn(min = 48.dp),
                    shape = RoundedCornerShape(100.dp),
                    color = ref.pillSurface,
                    contentColor = ref.pillContent,
                    border = BorderStroke(1.dp, ref.pillBorder),
                    tonalElevation = 0.dp,
                    shadowElevation = 0.dp,
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(text = hint, style = MaterialTheme.typography.labelLarge)
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun VerseDetail(
    modifier: Modifier,
    verse: VerseDto,
    fromCache: Boolean,
    selectedCommentary: Int,
    onSelectCommentary: (Int) -> Unit,
    onRefresh: () -> Unit,
    onSaveVerse: () -> Unit,
    onSaveCommentary: (CommentaryDto) -> Unit,
) {
    Column(
        modifier = modifier
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                text = verseReference(verse),
                style = MaterialTheme.typography.titleLarge,
                modifier = Modifier.weight(1f),
            )
            if (fromCache) {
                Text(
                    text = stringResource(R.string.bible_offline),
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.tertiary,
                )
            }
            IconButton(onClick = onRefresh) {
                Icon(
                    painter = painterResource(R.drawable.ic_refresh),
                    contentDescription = stringResource(R.string.bible_refresh),
                    modifier = Modifier.size(20.dp),
                )
            }
        }
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(16.dp)) {
                SelectionContainer {
                    Text(
                        text = verse.textDiacritized,
                        style = MaterialTheme.typography.bodyLarge,
                    )
                }
                Spacer(Modifier.height(10.dp))
                TextButton(onClick = onSaveVerse) {
                    Icon(
                        painter = painterResource(R.drawable.ic_bookmark),
                        contentDescription = null,
                        modifier = Modifier.size(18.dp),
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(stringResource(R.string.verse_save))
                }
            }
        }
        Spacer(Modifier.height(16.dp))
        Text(
            text = stringResource(R.string.bible_commentaries_title),
            style = MaterialTheme.typography.titleMedium,
        )
        Spacer(Modifier.height(8.dp))

        if (verse.commentaries.isEmpty()) {
            Text(
                text = stringResource(R.string.bible_no_commentaries),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        } else {
            val safeIndex = selectedCommentary.coerceIn(0, verse.commentaries.lastIndex)
            ScrollableTabRow(
                selectedTabIndex = safeIndex,
                edgePadding = 0.dp,
            ) {
                verse.commentaries.forEachIndexed { index, commentary ->
                    Tab(
                        selected = index == safeIndex,
                        onClick = { onSelectCommentary(index) },
                        text = {
                            Text(
                                text = commentary.father,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        },
                    )
                }
            }
            Spacer(Modifier.height(8.dp))
            CommentaryRow(
                commentary = verse.commentaries[safeIndex],
                onSave = { onSaveCommentary(verse.commentaries[safeIndex]) },
            )
        }
        Spacer(Modifier.height(24.dp))
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun RecentOrEmpty(
    modifier: Modifier,
    recent: List<CachedVerseEntity>,
    error: String?,
    onOpen: (String) -> Unit,
) {
    LazyColumn(
        modifier = modifier.fillMaxWidth(),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (error != null) {
            item {
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.errorContainer,
                        contentColor = MaterialTheme.colorScheme.onErrorContainer,
                    ),
                ) {
                    Text(
                        text = error,
                        modifier = Modifier.padding(12.dp),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }
            }
        }
        item {
            Column {
                Text(
                    text = stringResource(R.string.bible_empty_title),
                    style = MaterialTheme.typography.titleLarge,
                )
                Spacer(Modifier.height(4.dp))
                Text(
                    text = stringResource(R.string.bible_empty_body),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        if (recent.isNotEmpty()) {
            item {
                Text(
                    text = stringResource(R.string.bible_recent),
                    style = MaterialTheme.typography.titleMedium,
                )
            }
            items(recent, key = { it.verseId }) { cached ->
                Card(
                    onClick = { onOpen(cached.verseId) },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(12.dp)) {
                        Text(
                            text = cached.title,
                            style = MaterialTheme.typography.titleMedium,
                        )
                        Text(
                            text = cached.preview,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        }
    }
}
