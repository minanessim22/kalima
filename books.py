"""66-book Protestant/Van Dyck canon: (code, Arabic name, testament)."""
_OT = ("GEN التكوين|EXO الخروج|LEV اللاويين|NUM العدد|DEU التثنية|JOS يشوع|JDG القضاة|RUT راعوث|"
       "1SA صموئيل الأول|2SA صموئيل الثاني|1KI الملوك الأول|2KI الملوك الثاني|"
       "1CH أخبار الأيام الأول|2CH أخبار الأيام الثاني|EZR عزرا|NEH نحميا|EST أستير|JOB أيوب|"
       "PSA المزامير|PRO الأمثال|ECC الجامعة|SNG نشيد الأنشاد|ISA إشعياء|JER إرميا|LAM مراثي إرميا|"
       "EZK حزقيال|DAN دانيال|HOS هوشع|JOL يوئيل|AMO عاموس|OBA عوبديا|JON يونان|MIC ميخا|NAM ناحوم|"
       "HAB حبقوق|ZEP صفنيا|HAG حجي|ZEC زكريا|MAL ملاخي")
_NT = ("MAT متى|MRK مرقس|LUK لوقا|JHN يوحنا|ACT أعمال الرسل|ROM رومية|1CO كورنثوس الأولى|"
       "2CO كورنثوس الثانية|GAL غلاطية|EPH أفسس|PHP فيلبي|COL كولوسي|1TH تسالونيكي الأولى|"
       "2TH تسالونيكي الثانية|1TI تيموثاوس الأولى|2TI تيموثاوس الثانية|TIT تيطس|PHM فليمون|"
       "HEB العبرانيين|JAS يعقوب|1PE بطرس الأولى|2PE بطرس الثانية|1JN يوحنا الأولى|"
       "2JN يوحنا الثانية|3JN يوحنا الثالثة|JUD يهوذا|REV رؤيا يوحنا اللاهوتي")

def _parse(blob, testament):
    return [(c, n, testament) for c, n in (x.split(" ", 1) for x in blob.split("|"))]

BOOKS = _parse(_OT, "OT") + _parse(_NT, "NT")
BOOK_CODES = {c for c, _, _ in BOOKS}
assert len(BOOKS) == 66 and len(BOOK_CODES) == 66
