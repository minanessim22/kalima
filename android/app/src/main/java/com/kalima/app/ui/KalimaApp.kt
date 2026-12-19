package com.kalima.app.ui

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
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
import com.kalima.app.R
import com.kalima.app.di.AppContainer
import com.kalima.app.domain.SermonAction
import com.kalima.app.domain.resolveSermonAction
import com.kalima.app.ui.chat.ChatScreen
import com.kalima.app.ui.chat.ChatViewModel
import com.kalima.app.ui.journal.JournalScreen
import com.kalima.app.ui.journal.JournalViewModel
import com.kalima.app.ui.player.MiniPlayer
import com.kalima.app.ui.player.launchYouTube
import com.kalima.app.ui.reader.BibleReaderScreen
import com.kalima.app.ui.reader.BibleReaderViewModel
import com.kalima.app.ui.sermons.SermonsScreen
import com.kalima.app.ui.sermons.SermonsViewModel
import com.kalima.app.ui.theme.KalimaDesign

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
fun KalimaApp(container: AppContainer) {
    val navController = rememberNavController()
    val playbackState by container.playbackController.state.collectAsStateWithLifecycle()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route
    val context = LocalContext.current
    val navTokens = KalimaDesign.tokens.navigation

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
        containerColor = MaterialTheme.colorScheme.background,
        bottomBar = {
            Surface(
                color = navTokens.container,
                contentColor = MaterialTheme.colorScheme.onSurface,
                shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
                border = BorderStroke(1.dp, navTokens.border),
                tonalElevation = 0.dp,
                shadowElevation = 16.dp,
            ) {
                Column {
                    MiniPlayer(
                        state = playbackState,
                        onToggle = container.playbackController::togglePlayPause,
                        onClose = container.playbackController::close,
                    )
                    NavigationBar(
                        containerColor = Color.Transparent,
                        tonalElevation = 0.dp,
                    ) {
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
                                        modifier = Modifier.size(24.dp),
                                    )
                                },
                                label = {
                                    Text(
                                        text = stringResource(destination.labelRes),
                                        style = MaterialTheme.typography.labelMedium,
                                    )
                                },
                                colors = NavigationBarItemDefaults.colors(
                                    selectedIconColor = navTokens.selectedIcon,
                                    selectedTextColor = navTokens.selectedLabel,
                                    indicatorColor = navTokens.indicator,
                                    unselectedIconColor = navTokens.unselected,
                                    unselectedTextColor = navTokens.unselected,
                                ),
                            )
                        }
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
                        when (val action = resolveSermonAction(sermon)) {
                            is SermonAction.PlayAudio ->
                                playSermon(action.url, sermon.title, sermon.speaker, action.startSec)
                            is SermonAction.OpenYouTube -> launchYouTube(context, action.url)
                            SermonAction.Unavailable -> Unit
                        }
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
                        when (val action = resolveSermonAction(sermon)) {
                            is SermonAction.PlayAudio ->
                                playSermon(action.url, sermon.title, sermon.speaker, 0.0)
                            is SermonAction.OpenYouTube -> launchYouTube(context, action.url)
                            SermonAction.Unavailable -> Unit
                        }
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
                        when (val action = resolveSermonAction(sermon)) {
                            is SermonAction.PlayAudio ->
                                playSermon(action.url, sermon.title, sermon.speaker, action.startSec)
                            is SermonAction.OpenYouTube -> launchYouTube(context, action.url)
                            SermonAction.Unavailable -> Unit
                        }
                    },
                )
            }
        }
    }
}
