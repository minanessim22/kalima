package com.rafiq.app.ui.components

import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.RowScope
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable

/** Top bar that does not re-apply system-bar insets (the root Scaffold owns them). */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RafiqTopBar(
    title: String,
    actions: @Composable RowScope.() -> Unit = {},
) {
    TopAppBar(
        title = { Text(title) },
        actions = actions,
        windowInsets = WindowInsets(0, 0, 0, 0),
    )
}

