package com.kalima.app.ui.reader

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.kalima.app.data.local.CachedVerseEntity
import com.kalima.app.data.network.dto.CommentaryDto
import com.kalima.app.data.network.dto.VerseDto
import com.kalima.app.data.repository.BibleRepository
import com.kalima.app.data.repository.JournalRepository
import com.kalima.app.domain.ArabicVerseParser
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class BibleReaderUiState(
    val query: String = "",
    val verse: VerseDto? = null,
    val fromCache: Boolean = false,
    val isLoading: Boolean = false,
    val error: String? = null,
    val inputError: Boolean = false,
)

class BibleReaderViewModel(
    private val bibleRepository: BibleRepository,
    private val journalRepository: JournalRepository,
) : ViewModel() {

    private val _state = MutableStateFlow(BibleReaderUiState())
    val state: StateFlow<BibleReaderUiState> = _state.asStateFlow()

    val recent: StateFlow<List<CachedVerseEntity>> = bibleRepository.observeRecent(20)
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), emptyList())

    private val _toasts = MutableSharedFlow<String>(extraBufferCapacity = 4)
    val toasts: SharedFlow<String> = _toasts.asSharedFlow()

    private var loadedId: String? = null

    fun onQueryChange(value: String) {
        _state.update { it.copy(query = value, inputError = false) }
    }

    fun submitQuery() {
        val parsed = ArabicVerseParser.parse(_state.value.query)
        if (parsed == null) {
            _state.update { it.copy(inputError = true) }
            return
        }
        load(parsed.verseId)
    }

    /** Quick-picker chip: put the friendly Arabic reference in the field and load it. */
    fun submitReference(reference: String) {
        _state.update { it.copy(query = reference, inputError = false) }
        submitQuery()
    }

    fun load(verseId: String, forceRefresh: Boolean = false) {
        val normalized = verseId.trim().uppercase()
        if (normalized.isBlank()) return
        loadedId = normalized
        _state.update {
            it.copy(
                query = normalized,
                isLoading = true,
                error = null,
                inputError = false,
            )
        }
        viewModelScope.launch {
            bibleRepository.getVerse(normalized, forceRefresh)
                .onSuccess { load ->
                    if (loadedId == normalized) {
                        _state.update {
                            it.copy(
                                verse = load.verse,
                                fromCache = load.fromCache,
                                isLoading = false,
                            )
                        }
                    }
                }
                .onFailure {
                    if (loadedId == normalized) {
                        _state.update { it.copy(isLoading = false, error = LOAD_ERROR) }
                    }
                }
        }
    }

    fun refresh() {
        val verseId = _state.value.verse?.id ?: return
        load(verseId, forceRefresh = true)
    }

    fun saveVerse() {
        val verse = _state.value.verse ?: return
        viewModelScope.launch {
            val result = journalRepository.saveVerse(verse)
            _toasts.tryEmit(if (result.isSuccess) SAVED_TOAST else SAVE_ERROR)
        }
    }

    fun saveCommentary(commentary: CommentaryDto) {
        val verse = _state.value.verse ?: return
        viewModelScope.launch {
            val result = journalRepository.saveCommentary(verse, commentary)
            _toasts.tryEmit(if (result.isSuccess) SAVED_TOAST else SAVE_ERROR)
        }
    }

    private companion object {
        const val LOAD_ERROR = "مش قادر أحمّل الآية دلوقتي. جرّب تاني."
        const val SAVED_TOAST = "اتحفظ في الدفتر"
        const val SAVE_ERROR = "مش قادر أحفظ دلوقتي. جرّب تاني."
    }
}
