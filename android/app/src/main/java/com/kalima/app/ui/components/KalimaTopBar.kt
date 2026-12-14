package com.kalima.app.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.kalima.app.R
import com.kalima.app.ui.theme.KalimaDesign

/**
 * Branded top bar: the illuminated-page mark + serif title, with an optional
 * gold subtitle (used for the "كلمة — سلام لقلبك" home bar). The root Scaffold
 * owns the system-bar insets.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun KalimaTopBar(
    title: String,
    modifier: Modifier = Modifier,
    subtitle: String? = null,
    actions: @Composable RowScope.() -> Unit = {},
) {
    val tokens = KalimaDesign.tokens.topBar
    TopAppBar(
        modifier = modifier,
        title = {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(tokens.brandGap),
            ) {
                Surface(
                    modifier = Modifier.size(tokens.brandSize),
                    shape = CircleShape,
                    color = tokens.brandBackground,
                    contentColor = tokens.brandTint,
                    border = BorderStroke(1.dp, tokens.brandBorder),
                    tonalElevation = 0.dp,
                    shadowElevation = 1.dp,
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            painter = painterResource(R.drawable.ic_kalima_mark),
                            contentDescription = null,
                            tint = tokens.brandTint,
                            modifier = Modifier.size(tokens.glyphSize),
                        )
                    }
                }
                Column {
                    Text(
                        text = title,
                        style = MaterialTheme.typography.titleLarge,
                        color = tokens.title,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    subtitle?.takeIf { it.isNotBlank() }?.let { line ->
                        Text(
                            text = line,
                            style = MaterialTheme.typography.labelMedium,
                            color = tokens.subtitle,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        },
        actions = actions,
        colors = TopAppBarDefaults.topAppBarColors(
            containerColor = tokens.container,
            scrolledContainerColor = tokens.container,
            titleContentColor = tokens.title,
            actionIconContentColor = tokens.action,
        ),
        windowInsets = WindowInsets(0, 0, 0, 0),
    )
}
