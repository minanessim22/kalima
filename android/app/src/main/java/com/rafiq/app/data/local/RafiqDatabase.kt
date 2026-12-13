package com.rafiq.app.data.local

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase

@Database(
    entities = [CachedVerseEntity::class, JournalEntryEntity::class],
    version = 1,
    exportSchema = false,
)
abstract class RafiqDatabase : RoomDatabase() {
    abstract fun verseCacheDao(): VerseCacheDao
    abstract fun journalDao(): JournalDao

    companion object {
        @Volatile
        private var instance: RafiqDatabase? = null

        fun get(context: Context): RafiqDatabase =
            instance ?: synchronized(this) {
                instance ?: Room.databaseBuilder(
                    context.applicationContext,
                    RafiqDatabase::class.java,
                    "rafiq.db",
                )
                    .fallbackToDestructiveMigration()
                    .build()
                    .also { instance = it }
            }
    }
}

