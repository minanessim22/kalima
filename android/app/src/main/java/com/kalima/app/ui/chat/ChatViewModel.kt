package com.kalima.app.ui.chat

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.kalima.app.data.SessionStore
import com.kalima.app.data.network.dto.CommentaryDto
import com.kalima.app.data.network.dto.MetadataPayload
import com.kalima.app.data.network.dto.SafetyDto
import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.data.network.dto.VerseDto
import com.kalima.app.data.repository.ChatRepository
import com.kalima.app.data.repository.JournalRepository
import com.kalima.app.domain.ChatEvent
import com.kalima.app.domain.ChatStage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

enum class ChatStatus { IDLE, THINKING, RETRIEVING, STREAMING, WAKING }

sealed interface ChatMessage {
    val id: Long

    data class User(override val id: Long, val text: String) : ChatMessage

    data class Assistant(
        override val id: Long,
        val text: String,
        val decision: String,
        val verses: List<VerseDto>,
        val sermons: List<SermonDto>,
        val safety: SafetyDto?,
        val degraded: Boolean,
        val interrupted: Boolean = false,
    ) : ChatMessage
}

data class ChatUiState(
    val sessionId: String,
    val messages: List<ChatMessage> = emptyList(),
    val streamingText: String = "",
    val status: ChatStatus = ChatStatus.IDLE,
    val isSending: Boolean = false,
    val error: String? = null,
)

class ChatViewModel(
    private val chatRepository: ChatRepository,
    private val sessionStore: SessionStore,
    private val journalRepository: JournalRepository,
) : ViewModel() {

    private val _state = MutableStateFlow(ChatUiState(sessionId = sessionStore.sessionId()))
    val state: StateFlow<ChatUiState> = _state.asStateFlow()

    private val _toasts = MutableSharedFlow<String>(extraBufferCapacity = 8)
    val toasts: SharedFlow<String> = _toasts.asSharedFlow()

    private var streamJob: Job? = null
    private var wakingTimer: Job? = null
    private var nextId = 1L
    private var lastUserText: String? = null

    fun send(text: String) {
        val message = text.trim()
        if (message.isEmpty() || _state.value.isSending) return
        lastUserText = message
        val userMessage = ChatMessage.User(nextId++, message)
        _state.update {
            it.copy(
                messages = it.messages + userMessage,
                streamingText = "",
                status = ChatStatus.THINKING,
                isSending = true,
                error = null,
            )
        }
        startWakingTimer()
        streamJob?.cancel()
        streamJob = viewModelScope.launch {
            val sessionId = _state.value.sessionId
            try {
                chatRepository.stream(message, sessionId).collect { event -> handleEvent(event) }
            } catch (cancellation: CancellationException) {
                throw cancellation
            } catch (error: Exception) {
                finishWithError(error.message ?: DEFAULT_ERROR)
            } finally {
                wakingTimer?.cancel()
                if (_state.value.isSending) finishWithError(DEFAULT_ERROR)
            }
        }
    }

    fun retry() {
        val text = lastUserText ?: return
        _state.update { it.copy(error = null) }
        send(text)
    }

    fun clearError() {
        _state.update { it.copy(error = null) }
    }

    fun cancelStream() {
        if (!_state.value.isSending) return
        streamJob?.cancel()
        streamJob = null
        wakingTimer?.cancel()
        finishWithError(STOPPED_MESSAGE)
    }

    fun newConversation() {
        streamJob?.cancel()
        wakingTimer?.cancel()
        streamJob = null
        lastUserText = null
        nextId = 1L
        _state.value = ChatUiState(sessionId = sessionStore.reset())
    }

    fun saveVerse(verse: VerseDto) {
        viewModelScope.launch {
            val result = journalRepository.saveVerse(verse)
            _toasts.tryEmit(if (result.isSuccess) SAVED_TOAST else SAVE_ERROR)
        }
    }

    fun saveCommentary(verse: VerseDto, commentary: CommentaryDto) {
        viewModelScope.launch {
            val result = journalRepository.saveCommentary(verse, commentary)
            _toasts.tryEmit(if (result.isSuccess) SAVED_TOAST else SAVE_ERROR)
        }
    }

    fun saveSermon(sermon: SermonDto) {
        viewModelScope.launch {
            val result = journalRepository.saveSermonMoment(sermon)
            _toasts.tryEmit(if (result.isSuccess) SAVED_TOAST else SAVE_ERROR)
        }
    }

    private fun handleEvent(event: ChatEvent) {
        when (event) {
            is ChatEvent.Status -> {
                wakingTimer?.cancel()
                val status = when (event.stage) {
                    ChatStage.THINKING -> ChatStatus.THINKING
                    ChatStage.RETRIEVING -> ChatStatus.RETRIEVING
                    ChatStage.UNKNOWN -> ChatStatus.THINKING
                }
                _state.update { it.copy(status = status) }
            }

            is ChatEvent.Waking -> {
                _state.update { it.copy(status = ChatStatus.WAKING) }
            }

            is ChatEvent.Text -> {
                wakingTimer?.cancel()
                _state.update {
                    it.copy(
                        status = ChatStatus.STREAMING,
                        streamingText = it.streamingText + event.delta,
                    )
                }
            }

            is ChatEvent.Metadata -> finishWithMetadata(event.payload)
            is ChatEvent.ServerError -> finishWithError(event.message ?: DEFAULT_ERROR)
            is ChatEvent.Failed -> finishWithError(event.message)
        }
    }

    private fun finishWithMetadata(payload: MetadataPayload) {
        val assistantId = nextId++
        _state.update { current ->
            val text = current.streamingText
            val hasContent = text.isNotBlank() ||
                payload.verses.isNotEmpty() ||
                payload.sermons.isNotEmpty() ||
                payload.safety.addendumApplied
            val assistant = if (!hasContent) {
                null
            } else {
                ChatMessage.Assistant(
                    id = assistantId,
                    text = text,
                    decision = payload.decision,
                    verses = payload.verses,
                    sermons = payload.sermons,
                    safety = payload.safety,
                    degraded = payload.meta.degraded,
                )
            }
            current.copy(
                messages = if (assistant == null) current.messages else current.messages + assistant,
                streamingText = "",
                status = ChatStatus.IDLE,
                isSending = false,
            )
        }
    }

    private fun finishWithError(message: String) {
        val assistantId = nextId++
        _state.update { current ->
            val partial = current.streamingText
            val assistant = if (partial.isBlank()) {
                null
            } else {
                ChatMessage.Assistant(
                    id = assistantId,
                    text = partial,
                    decision = "error",
                    verses = emptyList(),
                    sermons = emptyList(),
                    safety = null,
                    degraded = true,
                    interrupted = true,
                )
            }
            current.copy(
                messages = if (assistant == null) current.messages else current.messages + assistant,
                streamingText = "",
                status = ChatStatus.IDLE,
                isSending = false,
                error = message,
            )
        }
    }

    private fun startWakingTimer() {
        wakingTimer?.cancel()
        wakingTimer = viewModelScope.launch {
            delay(8_000)
            _state.update { current ->
                if (current.isSending &&
                    current.streamingText.isEmpty() &&
                    (current.status == ChatStatus.THINKING || current.status == ChatStatus.RETRIEVING)
                ) {
                    current.copy(status = ChatStatus.WAKING)
                } else {
                    current
                }
            }
        }
    }

    private companion object {
        const val DEFAULT_ERROR = "مش قادر أكمل دلوقتي. اتأكد من النت وجرّب تاني."
        const val STOPPED_MESSAGE = "الرد اتوقف. جرّب تاني لما تحب."
        const val SAVED_TOAST = "اتحفظ في الدفتر"
        const val SAVE_ERROR = "مش قادر أحفظ دلوقتي. جرّب تاني."
    }
}

