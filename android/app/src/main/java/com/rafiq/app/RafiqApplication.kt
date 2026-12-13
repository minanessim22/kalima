package com.rafiq.app

import android.app.Application
import com.rafiq.app.di.AppContainer

class RafiqApplication : Application() {
    lateinit var container: AppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        container = AppContainer(this)
    }
}

