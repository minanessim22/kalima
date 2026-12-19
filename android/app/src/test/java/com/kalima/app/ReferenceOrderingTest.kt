package com.kalima.app

import com.kalima.app.data.network.dto.SafetyDto
import com.kalima.app.data.network.dto.SermonDto
import com.kalima.app.data.network.dto.VerseDto
import com.kalima.app.domain.crisisAddendum
import com.kalima.app.domain.featuredSermon
import com.kalima.app.domain.featuredVerse
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ReferenceOrderingTest {

    private fun verse(id: String, cited: Boolean = false) =
        VerseDto(id = id, cited = cited)

    private fun sermon(id: Long, cited: Boolean = false) =
        SermonDto(chunkId = id, cited = cited)

    @Test
    fun picksCitedVerseFirst() {
        val verses = listOf(verse("MAT-11-28"), verse("PSA-23-1", cited = true), verse("JHN-3-16"))
        assertEquals("PSA-23-1", featuredVerse(verses)?.id)
    }

    @Test
    fun fallsBackToFirstVerseWhenNoneCited() {
        val verses = listOf(verse("MAT-11-28"), verse("JHN-3-16"))
        assertEquals("MAT-11-28", featuredVerse(verses)?.id)
    }

    @Test
    fun returnsNullWhenNoVerses() {
        assertNull(featuredVerse(emptyList()))
    }

    @Test
    fun picksCitedSermonFirst() {
        val sermons = listOf(sermon(7L), sermon(12L, cited = true))
        assertEquals(12L, featuredSermon(sermons)!!.chunkId)
    }

    @Test
    fun crisisAddendumReturnsSingleAddendumAndFallsBack() {
        assertEquals("اتكلم مع أب اعترافك.", crisisAddendum(SafetyDto(addendum = "اتكلم مع أب اعترافك."), "fallback"))
        assertEquals("fallback", crisisAddendum(SafetyDto(addendum = null), "fallback"))
        assertEquals("fallback", crisisAddendum(SafetyDto(addendum = "   "), "fallback"))
    }
}
