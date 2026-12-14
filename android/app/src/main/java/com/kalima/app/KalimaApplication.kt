package com.kalima.app

import android.app.Application
import com.kalima.app.di.AppContainer

class KalimaApplication : Application() {
    lateinit var container: AppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        container = AppContainer(this)
    }
}

