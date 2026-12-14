package com.kalima.app.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/** Layer 1 — primitive spacing, radius and motion scales. */
@Immutable
internal data class KalimaSpacing(
    val xxs: Dp = 2.dp,
    val xs: Dp = 4.dp,
    val sm: Dp = 8.dp,
    val md: Dp = 12.dp,
    val lg: Dp = 16.dp,
    val xl: Dp = 24.dp,
    val xxl: Dp = 32.dp,
    val screenGutter: Dp = 20.dp,
)

@Immutable
internal data class KalimaRadii(
    val small: Dp = 10.dp,
    val medium: Dp = 16.dp,
    val large: Dp = 24.dp,
    val hero: Dp = 28.dp,
    val pill: Dp = 100.dp,
)

@Immutable
internal data class KalimaMotion(
    val quickMs: Int = 120,
    val standardMs: Int = 240,
    val gentleMs: Int = 420,
)

/**
 * Layer 3 — component tokens. Each value is derived from MaterialTheme.colorScheme
 * (layer 2), never from a raw hex value. Screens use these for visual decisions so
 * the calm parchment / olive / gold look stays consistent in light and dark modes.
 */
@Immutable
internal data class KalimaTopBarTokens(
    val container: Color,
    val title: Color,
    val subtitle: Color,
    val action: Color,
    val brandBackground: Color,
    val brandTint: Color,
    val brandBorder: Color,
    val brandSize: Dp = 40.dp,
    val glyphSize: Dp = 25.dp,
    val brandGap: Dp = 12.dp,
)

@Immutable
internal data class KalimaChatTokens(
    val canvas: Color,
    val userBubble: Color,
    val onUserBubble: Color,
    val assistantBubble: Color,
    val assistantBorder: Color,
    val assistantText: Color,
    val assistantLabel: Color,
    val starterSurface: Color,
    val starterContent: Color,
    val starterBorder: Color,
    val composerSurface: Color,
    val composerBorder: Color,
    val inputSurface: Color,
    val userBubbleShape: Shape,
    val assistantBubbleShape: Shape,
    val maxBubbleWidth: Dp = 320.dp,
)

@Immutable
internal data class KalimaReferenceTokens(
    val featuredShape: Shape,
    val compactShape: Shape,
    val verseSurface: Color,
    val verseBorder: Color,
    val verseBadgeSurface: Color,
    val verseBadgeContent: Color,
    val verseAction: Color,
    val sermonSurface: Color,
    val sermonBorder: Color,
    val sermonBadgeSurface: Color,
    val sermonBadgeContent: Color,
    val sermonActionSurface: Color,
    val sermonActionContent: Color,
    val commentarySurface: Color,
    val pillSurface: Color,
    val pillContent: Color,
    val pillBorder: Color,
    val carouselCardWidth: Dp = 300.dp,
)

@Immutable
internal data class KalimaNavigationTokens(
    val container: Color,
    val indicator: Color,
    val selectedIcon: Color,
    val selectedLabel: Color,
    val unselected: Color,
    val border: Color,
)

@Immutable
internal data class KalimaPlayerTokens(
    val container: Color,
    val border: Color,
    val title: Color,
    val meta: Color,
    val actionContainer: Color,
    val actionContent: Color,
    val progress: Color,
    val progressTrack: Color,
)

@Immutable
internal data class KalimaTokens(
    val spacing: KalimaSpacing,
    val radii: KalimaRadii,
    val motion: KalimaMotion,
    val topBar: KalimaTopBarTokens,
    val chat: KalimaChatTokens,
    val reference: KalimaReferenceTokens,
    val navigation: KalimaNavigationTokens,
    val player: KalimaPlayerTokens,
)

internal fun buildKalimaTokens(scheme: ColorScheme): KalimaTokens {
    val spacing = KalimaSpacing()
    val radii = KalimaRadii()
    return KalimaTokens(
        spacing = spacing,
        radii = radii,
        motion = KalimaMotion(),
        topBar = KalimaTopBarTokens(
            container = scheme.background,
            title = scheme.onBackground,
            subtitle = scheme.secondary,
            action = scheme.onSurfaceVariant,
            brandBackground = scheme.secondary,
            brandTint = scheme.onSecondary,
            brandBorder = scheme.secondaryContainer,
        ),
        chat = KalimaChatTokens(
            canvas = scheme.background,
            userBubble = scheme.primary,
            onUserBubble = scheme.onPrimary,
            assistantBubble = scheme.surfaceContainerLow,
            assistantBorder = scheme.outlineVariant.copy(alpha = 0.72f),
            assistantText = scheme.onSurface,
            assistantLabel = scheme.secondary,
            starterSurface = scheme.surfaceContainerLowest,
            starterContent = scheme.onSurface,
            starterBorder = scheme.outlineVariant.copy(alpha = 0.9f),
            composerSurface = scheme.background,
            composerBorder = scheme.outlineVariant.copy(alpha = 0.6f),
            inputSurface = scheme.surfaceContainerLowest,
            userBubbleShape = RoundedCornerShape(
                topStart = 22.dp, topEnd = 22.dp, bottomEnd = 22.dp, bottomStart = 8.dp,
            ),
            assistantBubbleShape = RoundedCornerShape(
                topStart = 8.dp, topEnd = 22.dp, bottomEnd = 22.dp, bottomStart = 22.dp,
            ),
        ),
        reference = KalimaReferenceTokens(
            featuredShape = RoundedCornerShape(radii.hero),
            compactShape = RoundedCornerShape(22.dp),
            verseSurface = scheme.surfaceContainerLowest,
            verseBorder = scheme.outlineVariant.copy(alpha = 0.78f),
            verseBadgeSurface = scheme.primaryContainer,
            verseBadgeContent = scheme.onPrimaryContainer,
            verseAction = scheme.primary,
            sermonSurface = scheme.surfaceContainerLow,
            sermonBorder = scheme.secondary.copy(alpha = 0.28f),
            sermonBadgeSurface = scheme.secondaryContainer,
            sermonBadgeContent = scheme.onSecondaryContainer,
            sermonActionSurface = scheme.secondaryContainer,
            sermonActionContent = scheme.onSecondaryContainer,
            commentarySurface = scheme.surfaceContainer,
            pillSurface = scheme.secondaryContainer,
            pillContent = scheme.onSecondaryContainer,
            pillBorder = scheme.secondary.copy(alpha = 0.3f),
        ),
        navigation = KalimaNavigationTokens(
            container = scheme.surfaceContainerLow,
            indicator = scheme.secondaryContainer,
            selectedIcon = scheme.onSecondaryContainer,
            selectedLabel = scheme.onSecondaryContainer,
            unselected = scheme.onSurfaceVariant,
            border = scheme.outlineVariant.copy(alpha = 0.7f),
        ),
        player = KalimaPlayerTokens(
            container = scheme.surfaceContainerHigh,
            border = scheme.outlineVariant.copy(alpha = 0.72f),
            title = scheme.onSurface,
            meta = scheme.onSurfaceVariant,
            actionContainer = scheme.secondaryContainer,
            actionContent = scheme.onSecondaryContainer,
            progress = scheme.secondary,
            progressTrack = scheme.outlineVariant.copy(alpha = 0.55f),
        ),
    )
}

internal val LocalKalimaTokens = staticCompositionLocalOf { buildKalimaTokens(LightKalimaColors) }

/** Public read-only access to layer-3 component tokens from a @Composable. */
internal object KalimaDesign {
    val tokens: KalimaTokens
        @Composable @ReadOnlyComposable get() = LocalKalimaTokens.current
}
