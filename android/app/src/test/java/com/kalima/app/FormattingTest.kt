package com.kalima.app

import com.kalima.app.domain.formatClock
import com.kalima.app.domain.formatDuration
import com.kalima.app.domain.normalizeVerseReference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class FormattingTest {

    @Test
    fun formatsClockForSermonMoments() {
        assertEquals("0:00", formatClock(0.0))
        assertEquals("12:34", formatClock(754.0))
        assertEquals("0:59", formatClock(59.9))
    }

    @Test
    fun formatsDurations() {
        assertEquals("30:00", formatDuration(1800))
        assertEquals("1:01:40", formatDuration(3700))
        assertEquals("0:05", formatDuration(5))
    }

    @Test
    fun normalizesVerseReferences() {
        assertEquals("MAT-11-28", normalizeVerseReference("MAT-11-28"))
        assertEquals("MAT-11-28", normalizeVerseReference(" mat 11:28 "))
        assertEquals("JHN-3-16", normalizeVerseReference("jhn_3_16"))
        assertEquals("MAT-11-28", normalizeVerseReference("MAT-١١-٢٨"))
    }

    @Test
    fun rejectsBadReferences() {
        assertNull(normalizeVerseReference(""))
        assertNull(normalizeVerseReference("متى 11:28"))
        assertNull(normalizeVerseReference("MAT-0-1"))
        assertNull(normalizeVerseReference("MAT-11"))
        assertNull(normalizeVerseReference("TOOLONG-1-1"))
    }
}
