package com.rafiq.app.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val LightColors = lightColorScheme(
    primary = Teal,
    onPrimary = Color.White,
    primaryContainer = Color(0xFFD6EFEC),
    onPrimaryContainer = Color(0xFF0B2B29),
    secondary = Gold,
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFF0E3CD),
    onSecondaryContainer = Color(0xFF2E2110),
    tertiary = Dusk,
    background = Sand,
    onBackground = Ink,
    surface = SurfaceLight,
    onSurface = Ink,
    surfaceVariant = Color(0xFFEAE2D6),
    onSurfaceVariant = Color(0xFF4A453D),
    error = ErrorWarm,
    onError = Color.White,
    errorContainer = Color(0xFFF9DEDC),
    onErrorContainer = Color(0xFF410E0B),
    outline = Color(0xFF7A7469),
)

private val DarkColors = darkColorScheme(
    primary = TealLight,
    onPrimary = Color(0xFF003733),
    primaryContainer = Color(0xFF0E4C48),
    onPrimaryContainer = Color(0xFFD6EFEC),
    secondary = Color(0xFFD8B98A),
    onSecondary = Color(0xFF3B2A12),
    secondaryContainer = Color(0xFF4A3A22),
    onSecondaryContainer = Color(0xFFF0E3CD),
    tertiary = Color(0xFF9DBFD2),
    background = Color(0xFF111416),
    onBackground = Color(0xFFE7E2DA),
    surface = SurfaceDark,
    onSurface = Color(0xFFE7E2DA),
    surfaceVariant = Color(0xFF3A3A35),
    onSurfaceVariant = Color(0xFFCFC8BC),
    error = Color(0xFFF2B8B5),
    onError = Color(0xFF601410),
    errorContainer = Color(0xFF8C1D18),
    onErrorContainer = Color(0xFFF9DEDC),
    outline = Color(0xFF938F86),
)

@Composable
fun RafiqTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    MaterialTheme(
        colorScheme = if (darkTheme) DarkColors else LightColors,
        typography = RafiqTypography,
        content = content,
    )
}

