package com.kalima.app.ui.theme

import androidx.compose.material3.Typography
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/**
 * Arabic-first type scale. Titles and scripture use the system serif (Naskh-like
 * warmth on Android); UI labels stay sans-serif. Letter spacing is zero because
 * spacing breaks connected Arabic letters. Body line-height is ~1.65×.
 */
private val ArabicSerif = FontFamily.Serif
private val ArabicSans = FontFamily.SansSerif

val KalimaTypography = Typography(
    displaySmall = TextStyle(
        fontFamily = ArabicSerif, fontWeight = FontWeight.SemiBold,
        fontSize = 32.sp, lineHeight = 46.sp, letterSpacing = 0.sp,
    ),
    headlineMedium = TextStyle(
        fontFamily = ArabicSerif, fontWeight = FontWeight.SemiBold,
        fontSize = 28.sp, lineHeight = 40.sp, letterSpacing = 0.sp,
    ),
    headlineSmall = TextStyle(
        fontFamily = ArabicSerif, fontWeight = FontWeight.SemiBold,
        fontSize = 25.sp, lineHeight = 38.sp, letterSpacing = 0.sp,
    ),
    titleLarge = TextStyle(
        fontFamily = ArabicSerif, fontWeight = FontWeight.SemiBold,
        fontSize = 22.sp, lineHeight = 32.sp, letterSpacing = 0.sp,
    ),
    titleMedium = TextStyle(
        fontFamily = ArabicSerif, fontWeight = FontWeight.Medium,
        fontSize = 18.sp, lineHeight = 28.sp, letterSpacing = 0.sp,
    ),
    titleSmall = TextStyle(
        fontFamily = ArabicSans, fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp, lineHeight = 24.sp, letterSpacing = 0.sp,
    ),
    bodyLarge = TextStyle(
        fontFamily = ArabicSerif, fontWeight = FontWeight.Normal,
        fontSize = 17.sp, lineHeight = 28.sp, letterSpacing = 0.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = ArabicSans, fontWeight = FontWeight.Normal,
        fontSize = 15.sp, lineHeight = 25.sp, letterSpacing = 0.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = ArabicSans, fontWeight = FontWeight.Normal,
        fontSize = 13.sp, lineHeight = 21.sp, letterSpacing = 0.sp,
    ),
    labelLarge = TextStyle(
        fontFamily = ArabicSans, fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp, lineHeight = 22.sp, letterSpacing = 0.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = ArabicSans, fontWeight = FontWeight.Medium,
        fontSize = 12.sp, lineHeight = 18.sp, letterSpacing = 0.sp,
    ),
    labelSmall = TextStyle(
        fontFamily = ArabicSans, fontWeight = FontWeight.Medium,
        fontSize = 11.sp, lineHeight = 16.sp, letterSpacing = 0.sp,
    ),
)
