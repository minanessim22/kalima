package com.rafiq.app.ui

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.rafiq.app.R
import com.rafiq.app.di.AppContainer
import com.rafiq.app.ui.chat.ChatScreen
import com.rafiq.app.ui.chat.ChatViewModel
import com.rafiq.app.ui.journal.JournalScreen
import com.rafiq.app.ui.journal.JournalViewModel
import com.rafiq.app.ui.player.MiniPlayer
import com.rafiq.app.ui.reader.BibleReaderScreen
import com.rafiq.app.ui.reader.BibleReaderViewModel
import com.rafiq.app.ui.sermons.SermonsScreen
import com.rafiq.app.ui.sermons.SermonsViewModel

private object Routes {
    const val CHAT = "chat"
    const val READER_BASE = "reader"
    const val READER_WITH_ARG = "reader/{verseId}"
    const val SERMONS = "sermons"
    const val JOURNAL = "journal"

    fun reader(verseId: String): String = "reader/${Uri.encode(verseId)}"
}

private enum class BottomDestination(val route: String, val iconRes: Int, val labelRes: Int) {
    CHAT(Routes.CHAT, R.drawable.ic_chat, R.string.nav_chat),
    READER(Routes.READER_BASE, R.drawable.ic_bible, R.string.nav_bible),
    SERMONS(Routes.SERMONS, R.drawable.ic_sermons, R.string.nav_sermons),
    JOURNAL(Routes.JOURNAL, R.drawable.ic_journal, R.string.nav_journal),
}

@Composable
fun RafiqApp(container: AppContainer) {
    val navController = rememberNavController()
    val playbackState by container.playbackController.state.collectAsStateWithLifecycle()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route
    val context = LocalContext.current

    val notificationLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { /* playback still works; the media notification is just hidden */ }

    val playSermon: (String, String, String?, Double) -> Unit = { url, title, speaker, startSec ->
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.POST_NOTIFICATIONS,
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            notificationLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        container.playbackController.playSermon(url, title, speaker, startSec)
    }

    Scaffold(
        bottomBar = {
            Column {
                MiniPlayer(
                    state = playbackState,
                    onToggle = container.playbackController::togglePlayPause,
                    onClose = container.playbackController::close,
                )
                NavigationBar {
                    BottomDestination.entries.forEach { destination ->
                        val selected = when (destination) {
                            BottomDestination.READER ->
                                currentRoute == Routes.READER_BASE ||
                                    currentRoute?.startsWith("${Routes.READER_BASE}/") == true

                            else -> currentRoute == destination.route
                        }
                        NavigationBarItem(
                            selected = selected,
                            onClick = {
                                navController.navigate(destination.route) {
                                    popUpTo(navController.graph.startDestinationId) {
                                        saveState = true
                                    }
                                    launchSingleTop = true
                                    restoreState = true
                                }
                            },
                            icon = {
                                Icon(
                                    painter = painterResource(destination.iconRes),
                                    contentDescription = null,
                                )
                            },
                            label = { Text(stringResource(destination.labelRes)) },
                        )
                    }
                }
            }
        },
    ) { padding ->
        NavHost(
            navController = navController,
            startDestination = Routes.CHAT,
            modifier = Modifier
                .padding(padding)
                .fillMaxSize(),
        ) {
            composable(Routes.CHAT) {
                val viewModel: ChatViewModel = viewModel(
                    factory = viewModelFactory {
                        initializer {
                            ChatViewModel(
                                chatRepository = container.chatRepository,
                                sessionStore = container.sessionStore,
                                journalRepository = container.journalRepository,
                            )
                        }
                    },
                )
                ChatScreen(
                    viewModel = viewModel,
                    onOpenReader = { verseId -> navController.navigate(Routes.reader(verseId)) },
                    onPlaySermon = { sermon ->
                        playSermon(sermon.audioUrl, sermon.title, sermon.speaker, sermon.startSec)
                    },
                )
            }

            composable(Routes.READER_BASE) {
                val viewModel: BibleReaderViewModel = viewModel(
                    factory = viewModelFactory {
                        initializer {
                            BibleReaderViewModel(
                                bibleRepository = container.bibleRepository,
                                journalRepository = container.journalRepository,
                            )
                        }
                    },
                )
                BibleReaderScreen(viewModel = viewModel, initialVerseId = null)
            }

            composable(
                route = Routes.READER_WITH_ARG,
                arguments = listOf(navArgument("verseId") { type = NavType.StringType }),
            ) { entry ->
                val verseId = entry.arguments?.getString("verseId")
                val viewModel: BibleReaderViewModel = viewModel(
                    factory = viewModelFactory {
                        initializer {
                            BibleReaderViewModel(
                                bibleRepository = container.bibleRepository,
                                journalRepository = container.journalRepository,
                            )
                        }
                    },
                )
                BibleReaderScreen(viewModel = viewModel, initialVerseId = verseId)
            }

            composable(Routes.SERMONS) {
                val viewModel: SermonsViewModel = viewModel(
                    factory = viewModelFactory {
                        initializer { SermonsViewModel(repository = container.sermonRepository) }
                    },
                )
                SermonsScreen(
                    viewModel = viewModel,
                    onPlay = { sermon ->
                        playSermon(sermon.audioUrl, sermon.title, sermon.speaker, 0.0)
                    },
                )
            }

            composable(Routes.JOURNAL) {
                val viewModel: JournalViewModel = viewModel(
                    factory = viewModelFactory {
                        initializer {
                            JournalViewModel(journalRepository = container.journalRepository)
                        }
                    },
                )
                JournalScreen(
                    viewModel = viewModel,
                    onOpenReader = { verseId -> navController.navigate(Routes.reader(verseId)) },
                    onPlaySermon = { sermon ->
                        playSermon(sermon.audioUrl, sermon.title, sermon.speaker, sermon.startSec)
                    },
                )
            }
        }
    }
}
