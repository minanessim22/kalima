package com.kalima.app.data.local

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase

@Database(
    entities = [CachedVerseEntity::class, JournalEntryEntity::class],
    version = 1,
    exportSchema = false,
)
abstract class KalimaDatabase : RoomDatabase() {
    abstract fun verseCacheDao(): VerseCacheDao
    abstract fun journalDao(): JournalDao

    companion object {
        @Volatile
        private var instance: KalimaDatabase? = null

        fun get(context: Context): KalimaDatabase =
            instance ?: synchronized(this) {
                instance ?: Room.databaseBuilder(
                    context.applicationContext,
                    KalimaDatabase::class.java,
                    "kalima.db",
                )
                    .fallbackToDestructiveMigration()
                    .build()
                    .also { instance = it }
            }
    }
}

