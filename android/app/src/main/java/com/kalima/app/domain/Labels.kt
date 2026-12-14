package com.kalima.app.domain

/** Backend tag keys mapped to calm Arabic labels (same taxonomy as M3/M4). */
object Labels {
    val emotions: List<Pair<String, String>> = listOf(
        "burnout" to "الإنهاك",
        "grief" to "الحزن",
        "anxiety" to "القلق",
        "guilt" to "الذنب",
        "loneliness" to "الوحدة",
        "anger" to "الغضب",
        "confusion" to "التشوش",
        "gratitude" to "الامتنان",
    )

    val topics: List<Pair<String, String>> = listOf(
        "work_stress" to "ضغط الشغل",
        "burnout" to "الإرهاق",
        "anxiety" to "القلق",
        "relationships" to "العلاقات",
        "hope" to "الرجاء",
        "repentance" to "التوبة",
        "forgiveness" to "المسامحة",
        "trust_in_god" to "الثقة في ربنا",
        "prayer" to "الصلاة",
        "suffering" to "الألم",
        "family" to "العيلة",
        "fear" to "الخوف",
        "patience" to "الصبر",
        "purpose" to "الهدف",
    )

    private val emotionMap: Map<String, String> = emotions.toMap()
    private val topicMap: Map<String, String> = topics.toMap()

    fun emotionLabel(key: String?): String = key?.let { emotionMap[it] ?: it } ?: ""
    fun topicLabel(key: String?): String = key?.let { topicMap[it] ?: it } ?: ""
}

