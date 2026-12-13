# --- kotlinx.serialization ---------------------------------------------------
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt

-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}

# Keep generated serializers for the API DTOs used through reified decode calls.
-keep,includedescriptorclasses class com.rafiq.app.**$$serializer { *; }
-keepclassmembers class com.rafiq.app.** {
    *** Companion;
}
-keepclasseswithmembers class com.rafiq.app.** {
    kotlinx.serialization.KSerializer serializer(...);
}

# OkHttp optional platform integrations (R8 full mode).
-dontwarn org.conscrypt.**
-dontwarn org.bouncycastle.**
-dontwarn org.openjsse.**

