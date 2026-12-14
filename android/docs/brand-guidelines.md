# Kalima — brand & interface guidelines

> **كلمة** · **سلام لقلبك**

Kalima is a quiet, Arabic-first pastoral companion. The design feels like warm paper,
ink, olive wood and a small flame of light on a page — not a dashboard, not a neon “AI” app.

## Brand idea

- **Name:** كلمة (Kalima) — “the Word”.
- **Tagline:** سلام لقلبك — “peace for your heart”.
- **Voice:** gentle Egyptian Arabic, personal, concise, never clinical or pushy. Safety copy stays fixed and server-owned.
- **Mark:** an ivory open page beneath a small flame of the Word, enclosed by a warm-gold halo on deep olive. It is an adaptive Android vector icon with light, dark and monochrome-friendly behaviour; UI surfaces reuse the same mark in a small gold seal.

## Three-layer token architecture

All UI values flow through one direction: **primitive → semantic → component**.

| Layer | File | Purpose |
|---|---|---|
| 1 · Primitive | `android/app/src/main/java/com/kalima/app/ui/theme/Color.kt`, `Tokens.kt` | Raw ivory, espresso, gold, olive, spacing, radii and motion values. Never referenced by screens. |
| 2 · Semantic | `Theme.kt`, `Type.kt` | Material 3 roles: `primary` = deep olive, `secondary` = warm gold, `background` = warm ivory / espresso, plus purpose-named typography and shapes. Dynamic Material You colours are intentionally disabled to protect the brand. |
| 3 · Component | `Tokens.kt` (`KalimaDesign.tokens`) | Purpose-built tokens for top bar, chat bubbles/chips, reference cards, navigation dock and mini-player. Screens and cards consume only `MaterialTheme.colorScheme` + `KalimaDesign.tokens`. |

## Palette

| Role | Light | Dark | Notes |
|---|---|---|---|
| Canvas / background | Warm Ivory `#FAF7F2` | Warm Espresso `#161412` | Continuous calm canvas. |
| Raised card surface | Parchment `#FFFCF7` / `surfaceContainerLowest` | Espresso `#1A1714` → `#2A241F` containers | Soft one-step lift, no heavy drop shadows. |
| Primary | Deep Olive `#2F5241` | Soft Olive `#A9C5B4`, container `#2F5241` | Send button, verse badges, focus. |
| Secondary / gold accent | Warm Gold/Bronze `#8A6636` | Soft Gold `#D8B57E` | Brand seal, subtitles, selected nav indicator, sermon play/pill accents. |
| Text | Ink `#28231D` on ivory | Ivory `#F3EDE4` on espresso | Secondary text `#5C5145` light / `#C8BBA9` dark. |
| Error / safety | `#A33A32` on `#FBE3DF` | `#F2B8B5` on `#8C1D18` | Deliberately separate from gold/olive accents so safety never reads as decoration. |

Measured contrast: Ink on Ivory 14.6:1 · Olive on Ivory 8.2:1 · Gold on Parchment 5.1:1 · Dark Ink on Espresso 15.8:1 · Soft Gold on Espresso 9.5:1.

## Typography & rhythm

- Arabic-first type scale in `Type.kt`: system **serif** for titles, chat prose and scripture; **sans-serif** for compact UI labels. Arabic shaping needs `letterSpacing = 0`.
- Chat and reading prose line-height is approximately **1.65×** (17sp / 28sp), never cramped.
- Spacing uses a 4/8dp rhythm (2/4/8/12/16/24/32) via `KalimaSpacing`; 20dp screen gutter; 48dp minimum touch targets.
- Corner language: 18–28dp rounded cards and a 28dp-radius bottom dock; 100dp pills; hairline `outlineVariant` borders rather than harsh dividers.

## Chat experience

- **Empty state:** warm seal, “أنا هنا أسمعك”, gentle explanation and four starter chips: مدايق من الشغل · حاسس بقلق · نفسي في كلمة رجاء · تعبان خالص. Tapping a chip sends the felt message without extra friction.
- **Bubbles:** user = deep olive with ivory prose; assistant = low parchment card with a hairline border and a small gold Kalima seal above it. 18dp horizontal / 14–15dp vertical padding, 320dp max measure.
- **De-cluttered references:** an assistant message shows **one featured Verse** (or featured sermon if there are no verses) plus a gold-soft pill `عرض كل المراجع (X)`. Expanding reveals calm horizontal `LazyRow` carousels of all verses and all sermon moments — never a vertical wall of large cards. A single reference needs no pill.
- **Verse card:** reference badge in olive-soft, serif diacritized text verbatim from the API, bookmark and open-reader actions, whole-card tap to expand attributed commentaries. Saving a commentary stays available inside each commentary row.
- **Sermon moment:** two-line title, speaker, clock + timestamp/duration pill, tonal circular play control and bookmark. Playing docks the warm mini-player above navigation.
- **Navigation:** four balanced items — المحادثة · الكتاب · العظات · الدفتر — with gold-soft selected indicator and generous labels. The mini-player is a rounded elevated card that fades/expands in only while Media3 is active.

## Motion & accessibility

- Motion is calm and short: 120ms press/exit, 240ms standard, 420ms gentle. Motion is limited to mini-player enter/exit, a small commentary reveal and list auto-scroll; buttons respond with Material ripple/pressed elevation.
- Touch targets are at least 48dp (icon buttons keep default M3 48dp hit areas even when the glyph is 20dp). Decorative icons pass `contentDescription = null`; every control has a descriptive Arabic label and state.
- Colour is never the only cue: labels, icons and shapes carry meaning. Light and dark roles are defined independently and mapped through semantic tokens.
- The layout is RTL at the root (`LayoutDirection.Rtl`), scrollable, IME-aware and respects edge-to-edge system bars. The chat reference deck is horizontally scrollable with explicit expand/collapse button — no swipe-only interaction.

## Asset references

- Adaptive launcher: `app/src/main/res/drawable/ic_launcher_foreground.xml`, `ic_launcher_monochrome.xml`, background `#2F5241`.
- In-app mark: `app/src/main/res/drawable/ic_kalima_mark.xml`.
- Full-colour preview: `docs/kalima-icon.svg`.
