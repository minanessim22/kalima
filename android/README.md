# Kalima Android Client (M6)

Part of [Kalima](../README.md).

Cloud-first Kotlin/Jetpack Compose thin client for the **Kalima** pastoral companion.
It talks only to the M5 backend over HTTPS and keeps a local Room cache/journal.

> **Legacy identifiers:** the current build still uses the Android package `com.rafiq.app`,
> app label `رفيق`, Gradle properties `rafiq.baseUrl` / `rafiq.apiKey`, and `Rafiq*` class
> names. The documentation brand is Kalima; a code/package rename is tracked as roadmap work.

| | |
|---|---|
| Stack | Kotlin 2.1 · Jetpack Compose Material 3 · Navigation Compose · Room · OkHttp · Media3 · kotlinx.serialization |
| Architecture | Clean MVVM, repositories + manual dependency container (no Hilt/Dagger) |
| Min / target SDK | 26 / 35 (compileSdk 35, JDK 17) |
| Release build | R8 minify + resource shrinking, vector-only assets |
| Size budget | 12–18 MB target; **measured release APK: 2.35 MB** (debug 13.5 MB incl. Compose tooling) |

## Screens

1. **Empathy Chat** (`ui/chat`)
   * Streams `POST /api/v1/chat/stream` over SSE and renders `status`, `text` deltas, and the final `metadata`.
   * Shows a friendly *“بنصحّي الخادم…”* state when a sleeping/scale-to-zero backend returns 502/503/504 or the first event is slow.
   * Renders verbatim **Verse Cards** (expandable multi-father commentaries), timestamped **Sermon Cards**, and the deterministic **Crisis Safety Card** when `safety.addendum_applied`.
   * Stop / retry controls, session id persisted across launches, “new conversation” reset.
2. **Bible & Commentaries Reader** (`ui/reader`)
   * Consumes `GET /api/v1/verses/{id}`; commentary tabs per father.
   * Read-through Room cache: visited verses open offline; “نسخة محفوظة” badge + refresh.
   * Recent-visited list; manual reference input (`MAT-11-28`, spaces/colons/Arabic digits accepted).
3. **Sermons by Mood/Topic** (`ui/sermons`)
   * Consumes `GET /api/v1/sermons?emotion=&topic=`; filter chips use the M3 taxonomies.
   * One tap starts Media3 playback; mini-player above the bottom navigation with a progress bar.
   * Playback runs in a `MediaSessionService`: lock-screen controls and media notification.
4. **Comfort Journal** (`ui/journal`)
   * Saved verses, father commentaries and sermon moments in Room.
   * Filter by kind, reopen a verse in the reader, replay a sermon moment, delete entries.

## Backend contract used

| Client action | Backend |
|---|---|
| Chat streaming | `POST /api/v1/chat/stream` (SSE frames: `status` / `text` / `metadata` / `error`) |
| Verse + commentaries | `GET /api/v1/verses/{verse_id}` |
| Sermon browse | `GET /api/v1/sermons?emotion=&topic=&limit=` |
| Optional shared secret | `X-API-Key` header (only when the backend sets `API_KEY`) |

The client never invents scripture: verse text comes from `metadata.verses[]` / the verse endpoint, sermon audio from `metadata.sermons[]`, and the crisis copy from `safety.addendum`. The chat bubble shows only the server-streamed prose.

## Project layout

```
android/
├── app/src/main/java/com/rafiq/app/
│   ├── data/
│   │   ├── network/        # OkHttp client, SSE parser/decoder, DTOs
│   │   ├── local/          # Room entities, DAOs, database
│   │   ├── repository/     # chat, bible (read-through cache), sermons, journal
│   │   └── SessionStore.kt
│   ├── domain/             # labels, formatting, journal model, chat events
│   ├── ui/
│   │   ├── chat/ reader/ sermons/ journal/
│   │   ├── components/     # verse/commentary/sermon/crisis cards, top bar
│   │   ├── player/         # MediaSessionService + controller + mini-player
│   │   ├── theme/          # calm Material 3 palette, Arabic typography
│   │   └── RafiqApp.kt     # bottom navigation + NavHost
│   ├── di/AppContainer.kt
│   ├── MainActivity.kt
│   └── RafiqApplication.kt
├── app/src/main/res/       # Arabic strings, vector drawables, adaptive icon only
├── app/src/test/           # SSE parser, metadata decoding, Room cache/journal
└── .github/workflows/android.yml
```

## Configure the backend URL + key

`BASE_URL` and `API_KEY` are injected into `BuildConfig` at build time. Choose one:

**Option A — `local.properties` (recommended, never committed):**

```properties
rafiq.baseUrl=https://<your-cloud-run-or-render-url>
rafiq.apiKey=your-optional-api-key
```

**Option B — Gradle properties:**

```bash
./gradlew assembleDebug -Prafiq.baseUrl=https://<your-cloud-run-or-render-url> -Prafiq.apiKey=secret
```

**Option C — default:** the build template still falls back to its old placeholder URL, so always set `rafiq.baseUrl` before shipping.

> `API_KEY` in a client APK is extractable. Use it as a coarse abuse filter only; do not treat it as a secret.

## Build & test

```bash
# JDK 17 + Android SDK 35 required (Android Studio Ladybug or newer)
./gradlew testDebugUnitTest      # JVM tests incl. Robolectric Room tests
./gradlew assembleDebug          # installable debug APK
./gradlew assembleRelease        # R8 + shrinkResources, unsigned
```

APK outputs: `app/build/outputs/apk/{debug,release}/`.

The release build is **unsigned** by default. To install it, add a signing config
in `app/build.gradle.kts` (create a keystore, add `signingConfigs`, reference it
from `buildTypes.release`) or use your existing Play release pipeline.

CI: `.github/workflows/android.yml` runs unit tests + `assembleRelease` on every push
and uploads the unsigned APK artifact.

## Size budget notes

* R8 (`isMinifyEnabled = true`) + `isShrinkResources = true` on release.
* No bundled fonts, raster images, icon packs or image-loading library (Coil),
  no Hilt/Ktor: OkHttp + kotlinx.serialization + manual DI.
* All icons are hand-written vector drawables; the launcher icon is an adaptive
  vector (no PNG densities).
* `ui-tooling` is `debugImplementation` only; Compose compiler is release-optimized.
* **Measured on this project:** release APK **2.35 MB** (`app-release-unsigned.apk`,
  4.24 MB uncompressed) — well inside the 12–18 MB budget, leaving headroom for
  future screens. Debug is 13.5 MB because it includes Compose UI tooling.
  Re-measure per build with Android Studio **Build → Analyze APK**.

## Verified locally

Built on Windows with Gradle 8.9, JDK 17 and Android SDK 35:

| Check | Result |
|---|---|
| `:app:assembleDebug` | success |
| `:app:testDebugUnitTest` | **19/19 tests pass** (SSE parser 6, metadata decoding 6, Room cache/journal 3, formatting/reference 4) |
| `:app:assembleRelease` | success incl. `lintVitalRelease`, R8 and resource shrinking |
| Release APK | 2.35 MB; contains `MetadataPayload$$serializer`, `RafiqDatabase_Impl`, `PlaybackService`, `MediaSessionService` (R8 keep rules verified) |
| Manifest/aapt2 | package `com.rafiq.app`, label `رفيق`, min 26 / target 35, media service exported with `mediaPlayback` |

No phone or emulator was attached to the build machine, so the UI itself was not
exercised at runtime here — install with `./gradlew installDebug` on a device/emulator
for the end-to-end check against the deployed M5 backend (Cloud Run or Render).

## Behaviour details

### Free-tier backend cold starts

Cloud Run scale-to-zero and Render free instances sleep. The client:
1. uses a 20 s connect / 120 s read timeout;
2. retries up to 3 times with 2–6 s backoff on connection failures and 502/503/504,
   emitting `ChatEvent.Waking` so the chat UI shows *“بنصحّي الخادم… أول تشغيل ممكن
   ياخد دقيقة”*;
3. shows the waking state after 8 s even on a silent connection, and replaces it as
   soon as the first `status`/`text` frame arrives.

### Room usage

Room is **only** a cache and the local journal:

* `verse_cache`: last visited verses (payload JSON + title/preview + timestamp), so
  the reader opens offline and the “recent verses” list survives restarts.
* `journal_entries`: saved verses / commentaries / sermon moments. Sermon payloads
  keep `audio_url` + `start_sec` so a saved moment replays at the right position.

There is no server data mirror: lists always come from the API; only verse payloads
are cached. `fallbackToDestructiveMigration()` is acceptable for v1 cache data.

### Media3

`PlaybackService` exposes a `MediaSession`; `PlaybackController` connects with a
`MediaController` and issues:

```kotlin
controller.setMediaItem(item)
controller.prepare()
controller.seekTo((startSec * 1000L).toLong())
controller.play()
```

so a sermon card resumes at the retrieved chunk timestamp. The mini-player and the
media notification/lock-screen controls share the same session.

### Crisis safety

When `metadata.safety.addendum_applied` is true (critical **or** elevated distress),
the chat renders the red safety card with the server’s deterministic addendum and
the “talk to your father of confession / a professional” guidance. It is never
dismissible, never LLM-generated, and no verse cards are invented for that turn.

### Arabic / RTL

The whole composition is wrapped in `CompositionLocalProvider(LocalLayoutDirection
provides LayoutDirection.Rtl)`, so the UI is RTL even on an English device. All
strings are Arabic resources, typography uses generous line heights for diacritics,
and verse text is selectable.

## Known limitations (v1)

* No pagination for sermons (backend returns up to 100; UI asks for 20).
* The reader navigates by verse reference only because M5 exposes verse-by-id, not
  chapter listing.
* Chat history is not persisted locally beyond the server session id + TTL memory.
* No offline queue for messages (a failed send must be retried manually).
* Release signing is intentionally not included; configure it for your keystore.
* Media3 notification needs `POST_NOTIFICATIONS` on Android 13+; playback itself
  works even if the permission is denied.

## Next steps

* Release signing + Play Console internal testing, baseline profile for startup.
* Optional: compress bge-m3 traffic by moving the reader to chapter endpoints
  (backend addition), offline sermon audio downloads, saved-chat persistence.
