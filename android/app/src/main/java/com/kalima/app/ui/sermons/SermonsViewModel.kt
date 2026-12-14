package com.kalima.app.ui.sermons

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.kalima.app.data.network.dto.SermonListItemDto
import com.kalima.app.data.repository.SermonRepository
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class SermonsUiState(
    val selectedEmotion: String? = null,
    val selectedTopic: String? = null,
    val sermons: List<SermonListItemDto> = emptyList(),
    val isLoading: Boolean = false,
    val error: String? = null,
)

class SermonsViewModel(
    private val repository: SermonRepository,
) : ViewModel() {

    private val _state = MutableStateFlow(SermonsUiState())
    val state: StateFlow<SermonsUiState> = _state.asStateFlow()

    private var loadJob: Job? = null

    init {
        load()
    }

    fun selectEmotion(emotion: String?) {
        if (_state.value.selectedEmotion == emotion) return
        _state.update { it.copy(selectedEmotion = emotion) }
        load()
    }

    fun selectTopic(topic: String?) {
        if (_state.value.selectedTopic == topic) return
        _state.update { it.copy(selectedTopic = topic) }
        load()
    }

    fun refresh() = load()

    private fun load() {
        loadJob?.cancel()
        _state.update { it.copy(isLoading = true, error = null) }
        loadJob = viewModelScope.launch {
            val snapshot = _state.value
            repository.list(
                emotion = snapshot.selectedEmotion,
                topic = snapshot.selectedTopic,
            ).onSuccess { sermons ->
                _state.update { it.copy(sermons = sermons, isLoading = false) }
            }.onFailure {
                _state.update { it.copy(isLoading = false, error = LOAD_ERROR) }
            }
        }
    }

    private companion object {
        const val LOAD_ERROR = "حصلت مشكلة في تحميل العظات. جرّب تاني."
    }
}

