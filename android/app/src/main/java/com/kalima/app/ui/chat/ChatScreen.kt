package com.kalima.app.ui.chat

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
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
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.kalima.app.R
import com.kalima.app.data.network.dto.CommentaryDto
import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.data.network.dto.VerseDto
import com.kalima.app.ui.components.CrisisCard
import com.kalima.app.ui.components.DegradedNote
import com.kalima.app.ui.components.KalimaTopBar
import com.kalima.app.ui.components.ReferenceDeck
import com.kalima.app.ui.theme.KalimaDesign

@Composable
fun ChatScreen(
    viewModel: ChatViewModel,
    onOpenReader: (String) -> Unit,
    onPlaySermon: (SermonDto) -> Unit,
) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val snackbarHostState = remember { SnackbarHostState() }
    val listState = rememberLazyListState()
    var showNewChatDialog by remember { mutableStateOf(false) }
    val tokens = KalimaDesign.tokens
    val chat = tokens.chat

    LaunchedEffect(Unit) {
        viewModel.toasts.collect { message -> snackbarHostState.showSnackbar(message) }
    }
    LaunchedEffect(state.messages.size, state.streamingText.length) {
        val total = listState.layoutInfo.totalItemsCount
        if (total > 0) listState.animateScrollToItem(total - 1)
    }

    Scaffold(
        containerColor = chat.canvas,
        topBar = {
            KalimaTopBar(
                title = stringResource(R.string.app_name),
                subtitle = stringResource(R.string.app_tagline),
                actions = {
                    FilledTonalIconButton(
                        onClick = { showNewChatDialog = true },
                        colors = IconButtonDefaults.filledTonalIconButtonColors(
                            containerColor = MaterialTheme.colorScheme.secondaryContainer,
                            contentColor = MaterialTheme.colorScheme.onSecondaryContainer,
                        ),
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_refresh),
                            contentDescription = stringResource(R.string.cd_new_chat),
                            modifier = Modifier.size(20.dp),
                        )
                    }
                },
            )
        },
        snackbarHost = { SnackbarHost(snackbarHostState) },
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
    ) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .fillMaxSize(),
        ) {
            LazyColumn(
                state = listState,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                contentPadding = PaddingValues(
                    horizontal = tokens.spacing.screenGutter,
                    vertical = tokens.spacing.lg,
                ),
                verticalArrangement = Arrangement.spacedBy(tokens.spacing.lg),
            ) {
                if (state.messages.isEmpty() && state.streamingText.isEmpty() && !state.isSending) {
                    item { ChatEmptyState(onSuggestion = viewModel::send) }
                }
                items(state.messages, key = { it.id }) { message ->
                    when (message) {
                        is ChatMessage.User -> UserBubble(message.text)
                        is ChatMessage.Assistant -> AssistantBlock(
                            message = message,
                            onOpenReader = onOpenReader,
                            onPlaySermon = onPlaySermon,
                            onSaveVerse = viewModel::saveVerse,
                            onSaveCommentary = viewModel::saveCommentary,
                            onSaveSermon = viewModel::saveSermon,
                        )
                    }
                }
                if (state.streamingText.isNotEmpty()) {
                    item {
                        Column(verticalArrangement = Arrangement.spacedBy(tokens.spacing.sm)) {
                            AssistantIdentity()
                            AssistantBubble(text = state.streamingText)
                        }
                    }
                }
                if (state.isSending && state.streamingText.isEmpty()) {
                    item { StatusRow(state.status) }
                }
            }
            state.error?.let { error ->
                ErrorBanner(
                    message = error,
                    onRetry = viewModel::retry,
                    onDismiss = viewModel::clearError,
                )
            }
            ChatComposer(
                enabled = !state.isSending,
                isSending = state.isSending,
                onSend = viewModel::send,
                onStop = viewModel::cancelStream,
            )
        }
    }

    if (showNewChatDialog) {
        AlertDialog(
            onDismissRequest = { showNewChatDialog = false },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            title = { Text(stringResource(R.string.chat_new_dialog_title), style = MaterialTheme.typography.titleLarge) },
            text = {
                Text(
                    stringResource(R.string.chat_new_dialog_body),
                    style = MaterialTheme.typography.bodyMedium,
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        showNewChatDialog = false
                        viewModel.newConversation()
                    },
                ) { Text(stringResource(R.string.common_ok)) }
            },
            dismissButton = {
                TextButton(onClick = { showNewChatDialog = false }) {
                    Text(stringResource(R.string.common_cancel))
                }
            },
        )
    }
}

/** Welcoming, low-pressure empty state with four gentle starter chips. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ChatEmptyState(onSuggestion: (String) -> Unit) {
    val tokens = KalimaDesign.tokens
    val chat = tokens.chat
    val suggestions = listOf(
        stringResource(R.string.chat_suggestion_1),
        stringResource(R.string.chat_suggestion_2),
        stringResource(R.string.chat_suggestion_3),
        stringResource(R.string.chat_suggestion_4),
    )
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = tokens.spacing.xl, bottom = tokens.spacing.md),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Surface(
            modifier = Modifier.size(92.dp),
            shape = CircleShape,
            color = MaterialTheme.colorScheme.primaryContainer,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.secondary.copy(alpha = 0.45f)),
            tonalElevation = 0.dp,
            shadowElevation = 0.dp,
        ) {
            Box(contentAlignment = Alignment.Center) {
                Icon(
                    painter = painterResource(R.drawable.ic_kalima_mark),
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.secondary,
                    modifier = Modifier.size(52.dp),
                )
            }
        }
        Text(
            text = stringResource(R.string.chat_empty_title),
            modifier = Modifier.padding(top = 22.dp),
            style = MaterialTheme.typography.headlineSmall,
            color = MaterialTheme.colorScheme.onBackground,
            textAlign = TextAlign.Center,
        )
        Text(
            text = stringResource(R.string.chat_empty_body),
            modifier = Modifier.padding(top = tokens.spacing.sm, start = 8.dp, end = 8.dp),
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
        Text(
            text = stringResource(R.string.chat_starters_label),
            modifier = Modifier.padding(top = tokens.spacing.xl),
            style = MaterialTheme.typography.labelLarge,
            color = MaterialTheme.colorScheme.secondary,
        )
        FlowRow(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = tokens.spacing.md, start = 8.dp, end = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(tokens.spacing.sm, Alignment.CenterHorizontally),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            suggestions.forEach { suggestion ->
                StarterChip(text = suggestion, onClick = { onSuggestion(suggestion) })
            }
        }
    }
}

@Composable
private fun StarterChip(text: String, onClick: () -> Unit) {
    val chat = KalimaDesign.tokens.chat
    Surface(
        onClick = onClick,
        modifier = Modifier.heightIn(min = 48.dp),
        shape = RoundedCornerShape(100.dp),
        color = chat.starterSurface,
        contentColor = chat.starterContent,
        border = BorderStroke(1.dp, chat.starterBorder),
        tonalElevation = 0.dp,
        shadowElevation = 0.dp,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Surface(
                modifier = Modifier.size(6.dp),
                shape = CircleShape,
                color = MaterialTheme.colorScheme.secondary,
                content = {},
            )
            Text(text = text, style = MaterialTheme.typography.labelLarge, maxLines = 1)
        }
    }
}

@Composable
private fun UserBubble(text: String) {
    val chat = KalimaDesign.tokens.chat
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.End,
    ) {
        Surface(
            color = chat.userBubble,
            contentColor = chat.onUserBubble,
            shape = chat.userBubbleShape,
            tonalElevation = 0.dp,
            shadowElevation = 0.dp,
            modifier = Modifier.widthIn(max = chat.maxBubbleWidth),
        ) {
            SelectionContainer {
                Text(
                    text = text,
                    modifier = Modifier.padding(horizontal = 18.dp, vertical = 14.dp),
                    style = MaterialTheme.typography.bodyLarge,
                )
            }
        }
    }
}

@Composable
private fun AssistantIdentity() {
    val chat = KalimaDesign.tokens.chat
    val spacing = KalimaDesign.tokens.spacing
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(spacing.sm),
    ) {
        Surface(
            modifier = Modifier.size(24.dp),
            shape = CircleShape,
            color = MaterialTheme.colorScheme.secondary,
            contentColor = MaterialTheme.colorScheme.onSecondary,
            tonalElevation = 0.dp,
        ) {
            Box(contentAlignment = Alignment.Center) {
                Icon(
                    painter = painterResource(R.drawable.ic_kalima_mark),
                    contentDescription = null,
                    modifier = Modifier.size(15.dp),
                )
            }
        }
        Text(
            text = stringResource(R.string.chat_assistant_label),
            style = MaterialTheme.typography.labelMedium,
            color = chat.assistantLabel,
        )
    }
}

@Composable
private fun AssistantBubble(text: String) {
    val chat = KalimaDesign.tokens.chat
    Surface(
        modifier = Modifier.widthIn(max = chat.maxBubbleWidth),
        shape = chat.assistantBubbleShape,
        color = chat.assistantBubble,
        contentColor = chat.assistantText,
        border = BorderStroke(1.dp, chat.assistantBorder),
        tonalElevation = 0.dp,
        shadowElevation = 0.dp,
    ) {
        SelectionContainer {
            Text(
                text = text,
                modifier = Modifier.padding(horizontal = 18.dp, vertical = 15.dp),
                style = MaterialTheme.typography.bodyLarge,
            )
        }
    }
}

@Composable
private fun AssistantBlock(
    message: ChatMessage.Assistant,
    onOpenReader: (String) -> Unit,
    onPlaySermon: (SermonDto) -> Unit,
    onSaveVerse: (VerseDto) -> Unit,
    onSaveCommentary: (VerseDto, CommentaryDto) -> Unit,
    onSaveSermon: (SermonDto) -> Unit,
) {
    val tokens = KalimaDesign.tokens
    Column(verticalArrangement = Arrangement.spacedBy(tokens.spacing.sm)) {
        AssistantIdentity()
        val text = if (message.interrupted) {
            message.text + "\n\n" + stringResource(R.string.chat_interrupted)
        } else {
            message.text
        }
        if (text.isNotBlank()) AssistantBubble(text = text)
        if (message.verses.isNotEmpty() || message.sermons.isNotEmpty()) {
            ReferenceDeck(
                verses = message.verses,
                sermons = message.sermons,
                onOpenReader = onOpenReader,
                onPlaySermon = onPlaySermon,
                onSaveVerse = onSaveVerse,
                onSaveCommentary = onSaveCommentary,
                onSaveSermon = onSaveSermon,
                modifier = Modifier.padding(top = tokens.spacing.xs),
            )
        }
        message.safety?.takeIf { it.addendumApplied }?.let { safety -> CrisisCard(safety) }
        if (message.degraded) DegradedNote()
    }
}

@Composable
private fun StatusRow(status: ChatStatus) {
    val label = when (status) {
        ChatStatus.WAKING -> stringResource(R.string.status_waking)
        ChatStatus.RETRIEVING -> stringResource(R.string.status_retrieving)
        ChatStatus.THINKING -> stringResource(R.string.status_thinking)
        ChatStatus.STREAMING -> stringResource(R.string.status_streaming)
        ChatStatus.IDLE -> return
    }
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        CircularProgressIndicator(
            modifier = Modifier.size(17.dp),
            strokeWidth = 2.dp,
            color = MaterialTheme.colorScheme.secondary,
        )
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun ErrorBanner(message: String, onRetry: () -> Unit, onDismiss: () -> Unit) {
    Surface(
        color = MaterialTheme.colorScheme.errorContainer,
        contentColor = MaterialTheme.colorScheme.onErrorContainer,
        shape = RoundedCornerShape(18.dp),
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 4.dp),
    ) {
        Row(
            modifier = Modifier.padding(start = 16.dp, end = 4.dp, top = 4.dp, bottom = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = message,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.weight(1f),
            )
            TextButton(
                onClick = onRetry,
                colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.onErrorContainer),
            ) {
                Text(stringResource(R.string.common_retry))
            }
            IconButton(onClick = onDismiss) {
                Icon(
                    painter = painterResource(R.drawable.ic_close),
                    contentDescription = stringResource(R.string.common_close),
                    tint = MaterialTheme.colorScheme.onErrorContainer,
                    modifier = Modifier.size(18.dp),
                )
            }
        }
    }
}

@Composable
private fun ChatComposer(
    enabled: Boolean,
    isSending: Boolean,
    onSend: (String) -> Unit,
    onStop: () -> Unit,
) {
    var text by rememberSaveable { mutableStateOf("") }
    val focusManager = LocalFocusManager.current
    val tokens = KalimaDesign.tokens
    val chat = tokens.chat

    fun submit() {
        if (!enabled || text.isBlank()) return
        onSend(text)
        text = ""
        focusManager.clearFocus()
    }

    Surface(
        color = chat.composerSurface,
        tonalElevation = 0.dp,
        shadowElevation = 0.dp,
    ) {
        Column {
            HorizontalDivider(color = chat.composerBorder.copy(alpha = 0.38f))
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .imePadding()
                    .padding(horizontal = 16.dp, vertical = 10.dp),
                verticalAlignment = Alignment.Bottom,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedTextField(
                    value = text,
                    onValueChange = { text = it.take(2000) },
                    modifier = Modifier.weight(1f),
                    placeholder = { Text(stringResource(R.string.chat_input_hint)) },
                    maxLines = 4,
                    shape = RoundedCornerShape(26.dp),
                    textStyle = MaterialTheme.typography.bodyLarge,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = MaterialTheme.colorScheme.onSurface,
                        unfocusedTextColor = MaterialTheme.colorScheme.onSurface,
                        focusedContainerColor = chat.inputSurface,
                        unfocusedContainerColor = chat.inputSurface,
                        cursorColor = MaterialTheme.colorScheme.secondary,
                        focusedBorderColor = MaterialTheme.colorScheme.secondary,
                        unfocusedBorderColor = chat.composerBorder,
                    ),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                    keyboardActions = KeyboardActions(onSend = { submit() }),
                )
                if (isSending) {
                    FilledIconButton(
                        onClick = onStop,
                        modifier = Modifier.size(52.dp),
                        shape = CircleShape,
                        colors = IconButtonDefaults.filledIconButtonColors(
                            containerColor = MaterialTheme.colorScheme.secondary,
                            contentColor = MaterialTheme.colorScheme.onSecondary,
                        ),
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_stop),
                            contentDescription = stringResource(R.string.chat_stop),
                        )
                    }
                } else {
                    FilledIconButton(
                        onClick = { submit() },
                        enabled = text.isNotBlank(),
                        modifier = Modifier.size(52.dp),
                        shape = CircleShape,
                        colors = IconButtonDefaults.filledIconButtonColors(
                            containerColor = MaterialTheme.colorScheme.primary,
                            contentColor = MaterialTheme.colorScheme.onPrimary,
                            disabledContainerColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.32f),
                            disabledContentColor = MaterialTheme.colorScheme.onPrimary.copy(alpha = 0.72f),
                        ),
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_send),
                            contentDescription = stringResource(R.string.chat_send),
                        )
                    }
                }
            }
        }
    }
}
