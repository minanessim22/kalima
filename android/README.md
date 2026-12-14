# Kalima Android Client (M6)

<p align="center"><img src="docs/kalima-icon.svg" width="112" alt="Kalima — كلمة" /></p>

**كلمة · سلام لقلبك**

Cloud-first Kotlin/Jetpack Compose thin client for the **Kalima** pastoral companion. It talks only to the M5 backend over HTTPS and keeps a local Room cache/journal. The client is fully rebranded from the old working title to **Kalima / كلمة**.

## Brand & UI overhaul

The interface is a calm, warm, Arabic-first reading room: parchment ivory in light mode, warm espresso in dark mode, deep olive for primary actions and warm gold/bronze for sacred accent and identity. It deliberately avoids harsh dark-gray/neon-tech contrast.

- **Display name:** `كلمة` (app label, launcher, chat top bar).
- **Subtitle:** `سلام لقلبك` under the top-bar title on the chat home.
- **Mark:** an ivory open page under a small flame of the Word, haloed in warm gold on deep olive. Adaptive foreground, monochrome themed icon and full-colour SVG preview are in `res/drawable/` and `docs/kalima-icon.svg`.
- **Design system:** explicit three-layer tokens — primitive colours/scales → semantic Material 3 roles → component tokens (`KalimaDesign.tokens`). Dynamic Material You colour is intentionally disabled so the brand palette is stable.
- **Typography:** Arabic-first system serif for titles, chat prose and scripture; sans-serif for compact labels; letter spacing zero; body line-height ≈ **1.65×**.
- **Touch & accessibility:** 48dp minimum tap targets, labelled controls, decorative icons hidden from semantics, independent light/dark contrast roles, RTL forced at the root, IME-aware composer and edge-to-edge system bars.

Full brand rationale, palette ratios and token references: [`docs/brand-guidelines.md`](docs/brand-guidelines.md).

### Redesigned empathy chat

- Welcoming empty state with the Kalima seal and four gentle starter chips: مدايق من الشغل · حاسس بقلق · نفسي في كلمة رجاء · تعبان خالص.
- Calm warm bubbles with ~1.65× Arabic line-height and comfortable padding.
- **No wall of cards:** each answer shows one featured verse (or featured sermon when there are no verses) and a gold-soft pill **`عرض كل المراجع (X)`**. Expanding reveals horizontally scrolling carousels of all verses and all sermon moments.
- Verse cards: olive-soft reference badge, verbatim diacritized text in serif, bookmark + open-reader actions; tapping the card expands attributed father commentaries.
- Sermon cards: clean two-line title, speaker, clock + timestamp/duration pill, tonal circular play button and bookmark.
- Four-item bottom navigation: المحادثة · الكتاب · العظات · الدفتر — inside a quietly elevated top-rounded dock, with the Media3 mini-player docked just above it only while playing.
- Mini-player: rounded elevated card with animated enter/exit, gold progress bar, buffering state, title/speaker/timestamp, play-pause and close.

## Stack

| | |
|---|---|
| Stack | Kotlin 2.1 · Jetpack Compose Material 3 · Navigation Compose · Room · OkHttp · Media3 · kotlinx.serialization |
| Architecture | Clean MVVM, repositories + manual dependency container (no Hilt/Dagger) |
| Identity | applicationId `com.kalima.app` (debug suffix `.debug`) · label `كلمة` · min/target SDK 26/35 · JDK 17 |
| Release build | R8 minify + resource shrinking, vector-only assets |
| Latest measured APKs | Release **2,482,451 bytes (2.37 MiB)** unsigned · Debug **14,264,890 bytes (13.60 MiB)** |

## Screens

1. **Empathy Chat** (`ui/chat`) — SSE streaming (`status` / `text` / `metadata` / `error`), warm bubbles, starter chips, featured reference + expandable carousels, crisis safety card, stop/retry, new-conversation reset and a friendly “server waking” state for Render/Cloud Run cold starts.
2. **Bible & Commentaries Reader** (`ui/reader`) — verse lookup by reference, verbatim diacritized text, per-father commentary tabs, Room read-through offline cache and recent verses.
3. **Sermons by Mood/Topic** (`ui/sermons`) — M3 emotion/topic filters, warm sermon list cards with duration pill and tonal play button, Media3 playback with mini-player and `MediaSessionService`.
4. **Comfort Journal** (`ui/journal`) — saved verses, commentaries and sermon moments in Room; filter, reopen/play and delete.

## Backend contract used

| Client action | Backend |
|---|---|
| Chat streaming | `POST /api/v1/chat/stream` (SSE frames `status` / `text` / `metadata` / `error`) |
| Verse + commentaries | `GET /api/v1/verses/{verse_id}` |
| Sermon browse | `GET /api/v1/sermons?emotion=&topic=&limit=` |
| Optional shared secret | `X-API-Key` header only when backend `API_KEY` is set |

The client never invents scripture: verse text comes from `metadata.verses[]` / the verse endpoint, sermon audio from `metadata.sermons[]`, and crisis copy from `safety.addendum`. The chat bubble shows only the server-streamed prose.

## Configure the backend URL + key

`BASE_URL` and `API_KEY` are injected into `BuildConfig` at build time. **Never commit `local.properties`** — it is gitignored.

**Option A — `local.properties` (recommended):**

```properties
kalima.baseUrl=https://kalima-api-kx0j.onrender.com
kalima.apiKey=<optional shared client key>
```

**Option B — Gradle properties:**

```bash
./gradlew assembleDebug -Pkalima.baseUrl=https://kalima-api-kx0j.onrender.com -Pkalima.apiKey=secret
```

**Option C — default:** the Gradle fallback points at `https://kalima-api-kx0j.onrender.com`. A local `kalima.baseUrl` overrides it.

> `API_KEY` in a client APK is extractable. Use it as a coarse abuse filter only; do not treat it as a secret.

## Build & test

```bash
# JDK 17 + Android SDK 35 required
./gradlew testDebugUnitTest      # JVM tests incl. Robolectric Room tests
./gradlew assembleDebug          # installable debug APK (com.kalima.app.debug)
./gradlew assembleRelease        # R8 + shrinkResources, unsigned (com.kalima.app)
```

Windows example:

```powershell
$env:JAVA_HOME = "<JDK 17 installation directory>"
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
Set-Location android
.\gradlew.bat testDebugUnitTest --console=plain --no-daemon
.\gradlew.bat assembleDebug --console=plain --no-daemon
```

Outputs: `app/build/outputs/apk/debug/app-debug.apk` and `app/build/outputs/apk/release/app-release-unsigned.apk`.

The release build is unsigned by default. Add a keystore/signing config or use your Play pipeline before distribution.

CI: `.github/workflows/android.yml` runs unit tests + `assembleRelease` and uploads the unsigned artifact `kalima-release-unsigned`.

## Verified locally

Built on Windows with Gradle 8.9, JDK 17 and Android SDK 35:

| Check | Result |
|---|---|
| `:app:testDebugUnitTest` | **19/19 tests pass** (SSE parser 6, metadata decoding 6, Room cache/journal 3, formatting/reference 4) |
| `:app:compileDebugKotlin` | success, no warnings |
| `:app:assembleDebug` | success — 14,264,890 bytes (13.60 MiB) |
| `:app:assembleRelease` | success incl. `lintVitalRelease`, R8, resource shrinking — 2,482,451 bytes (2.37 MiB) |
| `aapt2` debug manifest | package `com.kalima.app.debug`, label `كلمة`, launcher `com.kalima.app.MainActivity` |
| `aapt2` release manifest | package `com.kalima.app`, label `كلمة`, launcher `com.kalima.app.MainActivity` |
| BuildConfig | debug BASE_URL points at the Render backend; API key present (value not logged) |
| Icon preview | `docs/kalima-icon.svg` rendered and inspected at 512×512 |

The JVM suite covers data/network/formatting; no emulator or instrumented Compose screenshot test was available in this environment. Re-check the redesigned screens on a device/emulator for final visual acceptance.

## Project layout

```text
android/
├── app/src/main/java/com/kalima/app/
│   ├── data/                         # OkHttp client, SSE decoder, DTOs, Room, repositories
│   ├── domain/                       # labels, formatting, journal model, chat events
│   ├── ui/
│   │   ├── chat/ reader/ sermons/ journal/
│   │   ├── components/               # KalimaTopBar, ReferenceDeck, Verse/Sermon/Commentary/Crisis cards
│   │   ├── player/                   # MediaSessionService, controller, redesigned MiniPlayer
│   │   ├── theme/                    # Color.kt (primitives), Tokens.kt (component layer), Theme.kt, Type.kt
│   │   └── KalimaApp.kt              # four-tab dock + NavHost + mini-player docking
│   ├── di/AppContainer.kt
│   ├── MainActivity.kt
│   └── KalimaApplication.kt
├── app/src/main/res/
│   ├── drawable/                     # ic_kalima_mark, ic_launcher_foreground/monochrome, ic_time, UI icons
│   ├── mipmap-anydpi-v26/            # adaptive icon + round icon (with monochrome layer)
│   └── values/ values-night/         # Arabic strings, palette, light/dark window themes
├── docs/                             # brand-guidelines.md, kalima-icon.svg
└── .github/workflows/android.yml
```

## Behaviour details

### Free-tier backend cold starts

Cloud Run scale-to-zero and Render free instances sleep. The client uses a 20 s connect / 120 s read timeout, retries up to 3 times with 2–6 s backoff on connection failures and 502/503/504, emits `ChatEvent.Waking` so the UI shows “بنصحّي الخادم… أول تشغيل ممكن ياخد شوية”, and replaces it as soon as the first status/text frame arrives.

### Room usage

Room is **only** a cache and local journal: `verse_cache` keeps recently visited verses (payload JSON + title/preview + timestamp); the journal persists saved verses, commentaries and sermon moments. The database file is now `kalima.db` and preferences use `kalima_prefs`.

### Offline and network posture

- No cleartext traffic; only HTTPS to the configured backend and its R2 audio URLs.
- Session id is kept locally; chat turns live only in process memory on the server.
- R8 + resource shrinking; all icons are vector resources, no PNG density variants or bundled font files.
- Known boundary: conversation history is not persisted locally beyond the server session; remaining product limitations are tracked in the root README.
