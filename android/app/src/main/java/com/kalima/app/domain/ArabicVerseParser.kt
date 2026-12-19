package com.kalima.app.domain

/**
 * Arabic Bible reference parser: natural Egyptian/MSA input -> canonical verse id.
 */
object ArabicVerseParser {

    data class ParsedReference(val bookCode: String, val chapter: Int, val verse: Int) {
        val verseId: String get() = "$bookCode-$chapter-$verse"
    }

    /** Canonical Arabic book names matching books.py (all 66 books). */
    private val canonicalBooks: List<Pair<String, String>> = listOf(
        "GEN" to "التكوين", "EXO" to "الخروج", "LEV" to "اللاويين", "NUM" to "العدد",
        "DEU" to "التثنية", "JOS" to "يشوع", "JDG" to "القضاة", "RUT" to "راعوث",
        "1SA" to "صموئيل الأول", "2SA" to "صموئيل الثاني", "1KI" to "الملوك الأول",
        "2KI" to "الملوك الثاني", "1CH" to "أخبار الأيام الأول", "2CH" to "أخبار الأيام الثاني",
        "EZR" to "عزرا", "NEH" to "نحميا", "EST" to "أستير", "JOB" to "أيوب",
        "PSA" to "المزامير", "PRO" to "الأمثال", "ECC" to "الجامعة", "SNG" to "نشيد الأنشاد",
        "ISA" to "إشعياء", "JER" to "إرميا", "LAM" to "مراثي إرميا", "EZK" to "حزقيال",
        "DAN" to "دانيال", "HOS" to "هوشع", "JOL" to "يوئيل", "AMO" to "عاموس",
        "OBA" to "عوبديا", "JON" to "يونان", "MIC" to "ميخا", "NAM" to "ناحوم",
        "HAB" to "حبقوق", "ZEP" to "صفنيا", "HAG" to "حجي", "ZEC" to "زكريا",
        "MAL" to "ملاخي", "MAT" to "متى", "MRK" to "مرقس", "LUK" to "لوقا",
        "JHN" to "يوحنا", "ACT" to "أعمال الرسل", "ROM" to "رومية", "1CO" to "كورنثوس الأولى",
        "2CO" to "كورنثوس الثانية", "GAL" to "غلاطية", "EPH" to "أفسس", "PHP" to "فيلبي",
        "COL" to "كولوسي", "1TH" to "تسالونيكي الأولى", "2TH" to "تسالونيكي الثانية",
        "1TI" to "تيموثاوس الأولى", "2TI" to "تيموثاوس الثانية", "TIT" to "تيطس",
        "PHM" to "فليمون", "HEB" to "العبرانيين", "JAS" to "يعقوب", "1PE" to "بطرس الأولى",
        "2PE" to "بطرس الثانية", "1JN" to "يوحنا الأولى", "2JN" to "يوحنا الثانية",
        "3JN" to "يوحنا الثالثة", "JUD" to "يهوذا", "REV" to "رؤيا يوحنا اللاهوتي",
    )

    /** Common Arabic aliases, spelling variants and digit-prefixed numbered books. */
    private val extraAliases: Map<String, List<String>> = mapOf(
        "GEN" to listOf("تكوين"),
        "EXO" to listOf("خروج"),
        "LEV" to listOf("لاويين"),
        "NUM" to listOf("عدد"),
        "DEU" to listOf("تثنية", "تثنيه"),
        "JOS" to listOf("يشوع"), "JDG" to listOf("قضاة", "دينين"), "RUT" to listOf("راعوث"),
        "1SA" to listOf("1 صموئيل", "صموئيل الاول", "صموئيل الاولى", "اول صموئيل", "صمويل الاول"),
        "2SA" to listOf("2 صموئيل", "صموئيل الثاني", "صموئيل الثانيه", "ثاني صموئيل"),
        "1KI" to listOf("1 ملوك", "ملوك الاول", "ملوك الاولى", "الملوك الاول", "اول ملوك"),
        "2KI" to listOf("2 ملوك", "ملوك الثاني", "ملوك الثانيه", "الملوك الثاني", "ثاني ملوك"),
        "1CH" to listOf("1 اخبار الايام", "اخبار الايام الاول", "اخبار الايام الاولى", "اول اخبار الايام"),
        "2CH" to listOf("2 اخبار الايام", "اخبار الايام الثاني", "اخبار الايام الثانيه", "ثاني اخبار الايام"),
        "EZR" to listOf("عزرا"), "NEH" to listOf("نحميا"), "EST" to listOf("استير"), "JOB" to listOf("ايوب"),
        "PSA" to listOf("مزمور", "مزامير", "زبور", "مزمور داود", "مزامير داود"),
        "PRO" to listOf("امثال", "امثال سليمان", "حكم سليمان"),
        "ECC" to listOf("الجامعه", "جامعه"),
        "SNG" to listOf("نشيد الاناشيد", "نشيد الانشاد", "نشيد سليمان", "النشيد"),
        "ISA" to listOf("اشعيا", "اشعياء"), "JER" to listOf("ارميا"), "LAM" to listOf("مراثي", "مراثي ارميا"),
        "EZK" to listOf("حزقيال"), "DAN" to listOf("دانيال"), "HOS" to listOf("هوشع"),
        "JOL" to listOf("يويل", "يوايل"), "AMO" to listOf("عاموس"), "OBA" to listOf("عوبديا"),
        "JON" to listOf("يونان"), "MIC" to listOf("ميخا"), "NAM" to listOf("ناحوم"), "HAB" to listOf("حبقوق"),
        "ZEP" to listOf("صفنيا"), "HAG" to listOf("حجي"), "ZEC" to listOf("زكريا"), "MAL" to listOf("ملاخي"),
        "MAT" to listOf("متى", "متي", "انجيل متى", "بشارة متى"),
        "MRK" to listOf("مرقس", "انجيل مرقس"), "LUK" to listOf("لوقا", "انجيل لوقا"),
        "JHN" to listOf("يوحنا", "انجيل يوحنا"),
        "ACT" to listOf("اعمال", "اعمال الرسل"), "ROM" to listOf("روميه", "رومية", "روميا"),
        "1CO" to listOf("كورنثوس", "1 كورنثوس", "كورنثوس الاول", "كورنثوس الاولى", "اول كورنثوس"),
        "2CO" to listOf("2 كورنثوس", "كورنثوس الثاني", "كورنثوس الثانيه", "ثاني كورنثوس"),
        "GAL" to listOf("غلاطيه", "غلاطية"), "EPH" to listOf("افسس", "افسوس"),
        "PHP" to listOf("فيلبي", "فيلبى"), "COL" to listOf("كولوسي"),
        "1TH" to listOf("تسالونيكي", "1 تسالونيكي", "تسالونيكي الاول", "تسالونيكي الاولى", "اول تسالونيكي"),
        "2TH" to listOf("2 تسالونيكي", "تسالونيكي الثاني", "تسالونيكي الثانيه", "ثاني تسالونيكي"),
        "1TI" to listOf("تيموثاوس", "1 تيموثاوس", "تيموثاوس الاول", "تيموثاوس الاولى", "اول تيموثاوس"),
        "2TI" to listOf("2 تيموثاوس", "تيموثاوس الثاني", "تيموثاوس الثانيه", "ثاني تيموثاوس"),
        "TIT" to listOf("تيطس"), "PHM" to listOf("فليمون"), "HEB" to listOf("عبرانيين", "العبرانيين"),
        "JAS" to listOf("يعقوب"),
        "1PE" to listOf("1 بطرس", "بطرس الاول", "بطرس الاولى", "اول بطرس"),
        "2PE" to listOf("2 بطرس", "بطرس الثاني", "بطرس الثانيه", "ثاني بطرس"),
        "1JN" to listOf("1 يوحنا", "يوحنا الاول", "يوحنا الاولى", "اول يوحنا"),
        "2JN" to listOf("2 يوحنا", "يوحنا الثاني", "يوحنا الثانيه", "ثاني يوحنا"),
        "3JN" to listOf("3 يوحنا", "يوحنا الثالث", "يوحنا الثالثه", "ثالث يوحنا"),
        "JUD" to listOf("يهوذا"),
        "REV" to listOf("رؤيا", "رايا", "رؤيا يوحنا", "رؤيا يوحنا اللاهوتى", "سفر الرؤيا"),
    )

    private val wrapperWords = setOf("سفر", "انجيل", "رساله", "بشاره", "كتاب", "الكتاب")
    private val verseFillers = setOf("ايه", "الايه", "عدد", "العدد")

    /** All 66 canonical (code, Arabic name) pairs, useful for pickers and tests. */
    val supportedBooks: List<Pair<String, String>> get() = canonicalBooks

    private val aliasToCode: Map<String, String> = buildMap {
        for ((code, name) in canonicalBooks) {
            key(name)?.let { putIfAbsent(it, code) }
        }
        for ((code, aliases) in extraAliases) {
            for (alias in aliases) key(alias)?.let { put(it, code) }
        }
    }
    private val maxAliasTokens = aliasToCode.keys.maxOfOrNull { it.split(" ").size } ?: 1

    /** Parse a natural Arabic reference or a legacy raw id (e.g. PSA-23-1). */
    fun parse(raw: String): ParsedReference? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return null
        normalizeVerseReference(trimmed)?.let { legacy ->
            val parts = legacy.split("-")
            if (parts.size == 3) {
                val chapter = parts[1].toIntOrNull() ?: return@let
                val verse = parts[2].toIntOrNull() ?: return@let
                return ParsedReference(parts[0], chapter, verse)
            }
        }
        val tokens = tokenize(trimmed)
        if (tokens.isEmpty()) return null
        var start = 0
        while (start < tokens.size - 1 && tokens[start] in wrapperWords) start++
        val relevant = tokens.drop(start)
        for (size in minOf(maxAliasTokens, relevant.size) downTo 1) {
            val candidate = relevant.take(size).joinToString(" ")
            val code = aliasToCode[candidate] ?: continue
            val numbers = parseNumbers(relevant.drop(size)) ?: continue
            return ParsedReference(code, numbers.first, numbers.second)
        }
        return null
    }

    private fun key(alias: String): String? {
        val tokens = tokenize(alias)
        return if (tokens.isEmpty()) null else tokens.joinToString(" ")
    }

    private fun parseNumbers(rest: List<String>): Pair<Int, Int>? {
        val cleaned = rest.filter { it !in verseFillers }
        if (cleaned.isEmpty() || cleaned.size > 2) return null
        val numbers = cleaned.map { it.toIntOrNull() ?: return null }
        if (numbers.any { it < 1 }) return null
        val chapter = numbers[0]
        val verse = if (numbers.size == 2) numbers[1] else 1
        return chapter to verse
    }

    private fun tokenize(raw: String): List<String> {
        val converted = buildString {
            for (character in raw) {
                when {
                    character in '٠'..'٩' -> append('0' + (character - '٠'))
                    character in '۰'..'۹' -> append('0' + (character - '۰'))
                    character.isDiacritic() || character == 'ـ' -> Unit
                    else -> append(character)
                }
            }
        }
        val spaced = converted
            .replace(Regex("([0-9])([\\p{L}])"), "$1 $2")
            .replace(Regex("([\\p{L}])([0-9])"), "$1 $2")
        return spaced.split(Regex("[^\\p{L}\\p{N}]+"))
            .map(::normalizeWord)
            .filter { it.isNotEmpty() }
    }

    private fun normalizeWord(raw: String): String {
        val mapped = buildString {
            for (character in raw.lowercase()) {
                when (character) {
                    'أ', 'إ', 'آ', 'ٱ' -> append('ا')
                    'ى', 'ی' -> append('ي')
                    'ة' -> append('ه')
                    'ؤ', 'ئ' -> append('ا')
                    'ء' -> Unit
                    'ک' -> append('ك')
                    else -> append(character)
                }
            }
        }
        return if (mapped.length > 3 && mapped.startsWith("ال")) mapped.substring(2) else mapped
    }

    private fun Char.isDiacritic(): Boolean = this in '\u064B'..'\u065F' || this == '\u0670'

    /** Friendly suggestions for the compact quick-picker under the search bar. */
    val quickPicks: List<String> = listOf("مزمور 23", "يوحنا 3:16", "متى 6:33", "الأمثال 3:5", "رومية 8:28")
}
