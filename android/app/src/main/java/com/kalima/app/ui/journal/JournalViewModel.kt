package com.kalima.app.ui.journal

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.kalima.app.data.repository.JournalRepository
import com.kalima.app.domain.JournalEntry
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

enum class JournalFilter { ALL, VERSE, COMMENTARY, SERMON }

class JournalViewModel(
    private val journalRepository: JournalRepository,
) : ViewModel() {

    val entries: StateFlow<List<JournalEntry>> = journalRepository.observeEntries()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), emptyList())

    private val _filter = MutableStateFlow(JournalFilter.ALL)
    val filter: StateFlow<JournalFilter> = _filter.asStateFlow()

    private val _toasts = MutableSharedFlow<String>(extraBufferCapacity = 4)
    val toasts: SharedFlow<String> = _toasts.asSharedFlow()

    fun setFilter(filter: JournalFilter) {
        _filter.value = filter
    }

    fun delete(id: Long) {
        viewModelScope.launch {
            val result = journalRepository.delete(id)
            _toasts.tryEmit(if (result.isSuccess) DELETED_TOAST else DELETE_ERROR)
        }
    }

    private companion object {
        const val DELETED_TOAST = "اتحذفت من الدفتر"
        const val DELETE_ERROR = "حصلت مشكلة في الحذف. جرّب تاني."
    }
}

