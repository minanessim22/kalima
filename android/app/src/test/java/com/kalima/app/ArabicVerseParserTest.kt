package com.kalima.app

import com.kalima.app.domain.ArabicVerseParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ArabicVerseParserTest {

    private fun id(input: String): String? = ArabicVerseParser.parse(input)?.verseId

    @Test
    fun resolvesNaturalArabicReferences() {
        assertEquals("PSA-23-1", id("مزمور 23"))
        assertEquals("PSA-23-1", id("المزامير 23"))
        assertEquals("PSA-23-4", id("مزمور 23:4"))
        assertEquals("MAT-6-33", id("متى 6:33"))
        assertEquals("JHN-3-16", id("يوحنا 3:16"))
        assertEquals("PRO-29-20", id("الأمثال 29:20"))
        assertEquals("PRO-29-20", id("امثال 29 20"))
        assertEquals("1JN-4-18", id("1 يوحنا 4:18"))
        assertEquals("2CO-1-3", id("كورنثوس الثانية 1:3"))
    }

    @Test
    fun handlesArabicIndicDigitsAndPersianDigits() {
        assertEquals("ROM-8-28", id("روميه ٨:٢٨"))
        assertEquals("1CO-13-4", id("١ كورنثوس ١٣:٤"))
        assertEquals("1JN-4-18", id("١ يوحنا ٤:١٨"))
        assertEquals("2CO-1-3", id("كورنثوس الثانيه ١:٣"))
        assertEquals("ISA-53-5", id("أشعياء ٥٣:٥"))
        assertEquals("JER-29-11", id("ارميا ۲۹:۱۱"))
    }

    @Test
    fun handlesHamzaAndTaaMarbutaVariantsAndDefiniteArticle() {
        assertEquals("ISA-53-5", id("إشعيا 53:5"))
        assertEquals("ISA-53-5", id("اشعياء 53:5"))
        assertEquals("ECC-1-1", id("الجامعة 1:1"))
        assertEquals("ECC-1-1", id("الجامعه 1:1"))
        assertEquals("JER-29-11", id("إرميا 29:11"))
        assertEquals("JER-29-11", id("ارميا 29:11"))
        assertEquals("MAT-5-3", id("متي 5:3"))
        assertEquals("GEN-1-1", id("التكوين 1:1"))
        assertEquals("GEN-1-1", id("تكوين 1 1"))
        assertEquals("REV-21-4", id("رؤيا 21:4"))
        assertEquals("REV-21-4", id("رؤيا يوحنا اللاهوتي 21:4"))
    }

    @Test
    fun supportsOrdinalWordAndDigitPrefixForNumberedBooks() {
        assertEquals("1JN-4-18", id("يوحنا الأولى 4:18"))
        assertEquals("1JN-4-18", id("1 يوحنا 4:18"))
        assertEquals("2JN-1-1", id("2 يوحنا 1:1"))
        assertEquals("3JN-1-1", id("يوحنا الثالثة 1:1"))
        assertEquals("1SA-1-1", id("1 صموئيل 1:1"))
        assertEquals("2SA-1-1", id("صموئيل الثاني 1:1"))
        assertEquals("1CO-13-4", id("كورنثوس الأولى 13:4"))
        assertEquals("1TH-4-13", id("1 تسالونيكي 4:13"))
        assertEquals("2TI-1-7", id("2 تيموثاوس 1:7"))
        assertEquals("1PE-5-7", id("1 بطرس 5:7"))
        assertEquals("1KI-1-1", id("١ ملوك ١:١"))
    }

    @Test
    fun handlesOptionalWrapperWordsAndVerseFillers() {
        assertEquals("PSA-23-4", id("سفر المزامير 23:4"))
        assertEquals("ROM-8-28", id("رسالة رومية 8:28"))
        assertEquals("MAT-5-3", id("إنجيل متى 5:3"))
        assertEquals("JHN-3-16", id("بشارة يوحنا 3:16"))
        assertEquals("PSA-23-4", id("مزمور 23 آية 4"))
        assertEquals("PSA-23-4", id("مزمور 23 عدد 4"))
    }

    @Test
    fun keepsLegacyRawIdsWorking() {
        assertEquals("PSA-23-1", id("PSA-23-1"))
        assertEquals("MAT-6-33", id("mat 6:33"))
        assertEquals("JHN-3-16", id("JHN_3_16"))
        assertEquals("1JN-4-18", id("1JN-4-18"))
        assertEquals("PRO-29-20", id("PRO-٢٩-٢٠"))
    }

    @Test
    fun rejectsInvalidOrAmbiguousInputs() {
        assertNull(id(""))
        assertNull(id("   "))
        assertNull(id("مزمور"))
        assertNull(id("مزمور 0:1"))
        assertNull(id("متى 6:33:1"))
        assertNull(id("كتاب مجهول 1:1"))
        assertNull(id("hello world"))
    }

    @Test
    fun parsesEveryCanonicalBookName() {
        val books = ArabicVerseParser.supportedBooks
        assertEquals(66, books.size)
        assertEquals(66, books.map { it.first }.toSet().size)
        for ((code, name) in books) {
            val parsed = ArabicVerseParser.parse("$name ٤:٢")
            assertEquals("canonical name for $code ($name)", code, parsed?.bookCode)
            assertEquals(4, parsed?.chapter)
            assertEquals(2, parsed?.verse)
        }
    }

    @Test
    fun quickPicksAllParse() {
        assertTrue(ArabicVerseParser.quickPicks.isNotEmpty())
        for (pick in ArabicVerseParser.quickPicks) {
            assertTrue("quick pick should parse: $pick", ArabicVerseParser.parse(pick) != null)
        }
    }
}
