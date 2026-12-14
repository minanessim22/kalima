package com.kalima.app.ui.theme

import androidx.compose.ui.graphics.Color

/**
 * Layer 1 — primitive tokens.
 *
 * Raw, semantic-free values. Screens and shared components must never reference
 * these directly: they consume MaterialTheme.colorScheme (layer 2) or the
 * component tokens in [KalimaDesign] (layer 3).
 */
internal object KalimaPrimitive {
    // Parchment / ivory family
    val Ivory50 = Color(0xFFFAF7F2)
    val Ivory100 = Color(0xFFF4EEE4)
    val Ivory200 = Color(0xFFEDE4D7)
    val Ivory300 = Color(0xFFD8CCBD)
    val Parchment = Color(0xFFFFFCF7)
    val Paper50 = Color(0xFFFCF8F1)
    val Paper100 = Color(0xFFF6F0E6)
    val Paper200 = Color(0xFFF0E8DC)
    val Paper300 = Color(0xFFEADFD1)
    val White = Color(0xFFFFFFFF)

    // Warm ink and espresso family
    val Ink900 = Color(0xFF28231D)
    val Ink700 = Color(0xFF5C5145)
    val Espresso950 = Color(0xFF161412)
    val EspressoDeep = Color(0xFF120F0D)
    val Espresso925 = Color(0xFF1A1714)
    val Espresso900 = Color(0xFF1F1B18)
    val Espresso850 = Color(0xFF231F1B)
    val Espresso800 = Color(0xFF2A241F)
    val Espresso700 = Color(0xFF332C25)
    val Espresso600 = Color(0xFF40372F)
    val DarkInk = Color(0xFFF3EDE4)
    val DarkMuted = Color(0xFFC8BBA9)

    // Warm gold / bronze
    val Gold700 = Color(0xFF6B563C)
    val Gold600 = Color(0xFF8A6636)
    val Gold500 = Color(0xFFA27C49)
    val Gold400 = Color(0xFFC39B62)
    val Gold300 = Color(0xFFD8B57E)
    val Gold200 = Color(0xFFEAD8B8)
    val Gold100 = Color(0xFFF4E9D8)
    val Gold900 = Color(0xFF4A3824)
    val Gold950 = Color(0xFF352414)

    // Deep olive
    val Olive900 = Color(0xFF1E3B2D)
    val Olive800 = Color(0xFF203C30)
    val Olive700 = Color(0xFF2F5241)
    val Olive600 = Color(0xFF3E6654)
    val Olive500 = Color(0xFF527A67)
    val Olive300 = Color(0xFFA9C5B4)
    val Olive200 = Color(0xFFC7D8CD)
    val Olive100 = Color(0xFFE2ECE5)
    val Olive50 = Color(0xFFEFF5F1)

    // Supporting warm neutrals and status colors
    val OutlineLight = Color(0xFF897B6B)
    val OutlineDark = Color(0xFF9D8E7B)
    val OutlineVariantDark = Color(0xFF4D4337)
    val Error600 = Color(0xFFA33A32)
    val Error300 = Color(0xFFF2B8B5)
    val Error900 = Color(0xFF601410)
    val Error100 = Color(0xFFFFDAD6)
    val ErrorContainerLight = Color(0xFFFBE3DF)
    val ErrorContainerOnLight = Color(0xFF4A100C)
    val ErrorContainerDark = Color(0xFF8C1D18)
    val Scrim = Color(0xFF000000)
}
