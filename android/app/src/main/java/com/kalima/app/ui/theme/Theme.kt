package com.kalima.app.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.unit.dp

/** Layer 2 — semantic roles. Warm ivory + espresso, with olive primary and gold secondary. */
internal val LightKalimaColors = lightColorScheme(
    primary = KalimaPrimitive.Olive700,
    onPrimary = KalimaPrimitive.Ivory50,
    primaryContainer = KalimaPrimitive.Olive100,
    onPrimaryContainer = KalimaPrimitive.Olive900,
    secondary = KalimaPrimitive.Gold600,
    onSecondary = KalimaPrimitive.Ivory50,
    secondaryContainer = KalimaPrimitive.Gold100,
    onSecondaryContainer = KalimaPrimitive.Gold950,
    tertiary = KalimaPrimitive.Gold700,
    onTertiary = KalimaPrimitive.Ivory50,
    tertiaryContainer = KalimaPrimitive.Gold100,
    onTertiaryContainer = KalimaPrimitive.Ink900,
    background = KalimaPrimitive.Ivory50,
    onBackground = KalimaPrimitive.Ink900,
    surface = KalimaPrimitive.Parchment,
    onSurface = KalimaPrimitive.Ink900,
    surfaceVariant = KalimaPrimitive.Ivory200,
    onSurfaceVariant = KalimaPrimitive.Ink700,
    surfaceTint = KalimaPrimitive.Olive700,
    inverseSurface = KalimaPrimitive.Espresso700,
    inverseOnSurface = KalimaPrimitive.Ivory50,
    inversePrimary = KalimaPrimitive.Olive300,
    error = KalimaPrimitive.Error600,
    onError = KalimaPrimitive.White,
    errorContainer = KalimaPrimitive.ErrorContainerLight,
    onErrorContainer = KalimaPrimitive.ErrorContainerOnLight,
    outline = KalimaPrimitive.OutlineLight,
    outlineVariant = KalimaPrimitive.Ivory300,
    scrim = KalimaPrimitive.Scrim,
    surfaceBright = KalimaPrimitive.Parchment,
    surfaceDim = KalimaPrimitive.Ivory50,
    surfaceContainerLowest = KalimaPrimitive.Parchment,
    surfaceContainerLow = KalimaPrimitive.Paper50,
    surfaceContainer = KalimaPrimitive.Paper100,
    surfaceContainerHigh = KalimaPrimitive.Paper200,
    surfaceContainerHighest = KalimaPrimitive.Paper300,
)

internal val DarkKalimaColors = darkColorScheme(
    primary = KalimaPrimitive.Olive300,
    onPrimary = KalimaPrimitive.Espresso950,
    primaryContainer = KalimaPrimitive.Olive700,
    onPrimaryContainer = KalimaPrimitive.Olive100,
    secondary = KalimaPrimitive.Gold300,
    onSecondary = KalimaPrimitive.Espresso950,
    secondaryContainer = KalimaPrimitive.Gold900,
    onSecondaryContainer = KalimaPrimitive.Gold100,
    tertiary = KalimaPrimitive.Gold300,
    onTertiary = KalimaPrimitive.Espresso950,
    tertiaryContainer = KalimaPrimitive.Gold900,
    onTertiaryContainer = KalimaPrimitive.Gold100,
    background = KalimaPrimitive.Espresso950,
    onBackground = KalimaPrimitive.DarkInk,
    surface = KalimaPrimitive.Espresso900,
    onSurface = KalimaPrimitive.DarkInk,
    surfaceVariant = KalimaPrimitive.Espresso600,
    onSurfaceVariant = KalimaPrimitive.DarkMuted,
    surfaceTint = KalimaPrimitive.Olive300,
    inverseSurface = KalimaPrimitive.DarkInk,
    inverseOnSurface = KalimaPrimitive.Espresso700,
    inversePrimary = KalimaPrimitive.Olive700,
    error = KalimaPrimitive.Error300,
    onError = KalimaPrimitive.Error900,
    errorContainer = KalimaPrimitive.ErrorContainerDark,
    onErrorContainer = KalimaPrimitive.Error100,
    outline = KalimaPrimitive.OutlineDark,
    outlineVariant = KalimaPrimitive.OutlineVariantDark,
    scrim = KalimaPrimitive.Scrim,
    surfaceBright = KalimaPrimitive.Espresso600,
    surfaceDim = KalimaPrimitive.Espresso950,
    surfaceContainerLowest = KalimaPrimitive.EspressoDeep,
    surfaceContainerLow = KalimaPrimitive.Espresso925,
    surfaceContainer = KalimaPrimitive.Espresso850,
    surfaceContainerHigh = KalimaPrimitive.Espresso800,
    surfaceContainerHighest = KalimaPrimitive.Espresso700,
)

internal val KalimaShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(18.dp),
    large = RoundedCornerShape(24.dp),
    extraLarge = RoundedCornerShape(32.dp),
)

@Composable
fun KalimaTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    // Fixed brand palette: intentionally no Material You dynamic colors.
    val colorScheme = if (darkTheme) DarkKalimaColors else LightKalimaColors
    val tokens = buildKalimaTokens(colorScheme)
    CompositionLocalProvider(LocalKalimaTokens provides tokens) {
        MaterialTheme(
            colorScheme = colorScheme,
            typography = KalimaTypography,
            shapes = KalimaShapes,
            content = content,
        )
    }
}
