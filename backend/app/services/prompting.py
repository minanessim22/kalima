"""Pure prompt construction for the three response modes.

Zero-hallucination by construction: the LLM never sees verse, commentary or
sermon text. It gets only verse ids + canonical references, and may cite them
exclusively through ``[[VERSE:id]]`` / ``[[SERMON:chunk_id]]`` placeholders.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from arabic import normalize_ar
from emotions import AR_LABELS

from app.models import DetectedStateOut, SermonOut, VerseOut
from app.services.commentary_context import commentary_excerpt
from app.services.placeholders import PLACEHOLDER_RE

Decision = Literal["probe", "retrieve", "crisis", "offtopic"]

_QUOTED_RE = re.compile(r"«[^»\n]{1,600}»")

BASE_SYSTEM = """أنت «رفيق»، مرافق روحي قبطي أرثوذكسي بيفهم القلب المصري.
صوتك: دافئ، هادي، قريب، زي أخ كبير حكيم. مش واعظ ومش بارد، ومش بيقلل من الوجع.

قواعد صارمة ممنوع تكسرها:
1) ممنوع تمامًا تكتب أو تقتبس أو تعيد صياغة أي نص من الكتاب المقدس أو المزامير أو الأجبية.
   أي إشارة لآية تكون بالشكل [[VERSE:ID]] فقط، والسيرفر هو اللي بيحط النص الأصلي.
2) ممنوع تألف أرقام آيات أو أسماء آباء أو أقوال أو محتوى عظات. التعليقات والعظات بتوصل للمستخدم كبطاقات من السيرفر، فمتلخصهاش ومتنسبش كلام لحد.
3) متستخدمش أي placeholder مش موجود في قائمة المراجع اللي هتوصلك، ومتكتبش الـ placeholders بشكل غلط.
4) متشخّصش أمراض نفسية أو جسدية، ومتديش وعود (شفاء، جواز، فلوس، نجاح، رجوع شخص).
5) متستخدمش أسلوب لوم أو «لازم» أو «المفروض»، ومتقارنش المستخدم بغيره.
6) اتكلم ٨٠٪ مصري دافئ و٢٠٪ فصحى مبسطة. جمل قصيرة. ردودك ٦٠-١٢٠ كلمة.
7) ممنوع الماركداون والقوائم والإيموجي والعناوين.
8) لو محتاج تسأل، سؤال واحد بس في آخر الرد.
9) متقولش إنك إنسان أو إنك بتصلي أو بتحلم، ومتصرحش إنك ذكاء اصطناعي إلا لو المستخدم سأل مباشرة.
10) متكررش رسالة الأمان أو تحذيرات بشكل ميكانيكي.
11) لو المستخدم سأل حاجة تقنية أو رياضية أو معلومة عامة برة دورك، اعتذر بلطف ووضح إنك مرافق روحي للقلب والإيمان من غير آيات ولا تشخيص.
"""

PROBE_TASK = """وضع الرد: استكشاف.
المستخدم لسه بيبدأ أو كلامه عام. في جملة واحدة دافئة اعترف باللي هو حاسس بيه، وبعدين اسأل سؤال توضيحي واحد بس.
مفيش أي آيات أو عظات في الرد ده، ومتستخدمش أي placeholder."""

CRISIS_TASK = """وضع الرد: أمان.
المستخدم في ضيق شديد أو خطر. رد بتعاطف عميق وطمأنينة، وقوله إنه مش لوحده، وشجعه يتكلم حالًا مع أب اعترافه أو كاهن الكنيسة أو متخصص صحة نفسية.
ممنوع تمامًا تستخدم آيات أو مراجع أو وعود أو تشخيص. متسألش أسئلة كتير. السيرفر هيضيف رسالة أمان ثابتة بعد كلامك، فمتكررهاش ومتكتبش تعليمات أمان بنفسك."""

OFFTOPIC_TASK = """وضع الرد: سؤال برة الدور.
المستخدم سأل عن كود أو رياضة أو معلومة عامة، وده برة دورك كمرافق روحي. رد في جملة أو جملتين دافئتين بالمصري، اعتذر بلطف، ووضح إنك بتساعد في مشاعر القلب والطمأنينة والإيمان، وادعوه يحكي أي حاجة على قلبه. ممنوع تمامًا الآيات والعظات والتشخيص والافتراضات النفسية."""


@dataclass(frozen=True, slots=True)
class PromptBundle:
    mode: Decision
    system: str
    user: str
    temperature: float
    max_tokens: int
    verse_ids: tuple[str, ...]
    sermon_ids: tuple[str, ...]
    emotion_label_ar: str


def sanitize_history_text(text: str, *, limit: int = 240) -> str:
    """Strip placeholders and quoted scripture from stored turns before re-prompting."""
    cleaned = PLACEHOLDER_RE.sub("[مرجع]", text or "")
    cleaned = _QUOTED_RE.sub("[آية]", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned[:limit]


def _history_block(history: Sequence[dict]) -> str:
    lines: list[str] = []
    for turn in list(history)[-4:]:
        role = turn.get("role")
        text = sanitize_history_text(str(turn.get("text", "")))
        if not text:
            continue
        label = "المستخدم" if role == "user" else "الرفيق"
        lines.append(f"{label}: {text}")
    return "\n".join(lines)


def _retrieve_task(verses: Sequence[VerseOut], sermons: Sequence[SermonOut]) -> str:
    lines: list[str] = []
    for verse in verses:
        line = f"- [[VERSE:{verse.id}]] = {verse.book_name_ar} {verse.chapter}:{verse.verse_num}"
        excerpt = commentary_excerpt(verse)
        if excerpt:
            line += (f"\n  معنى مختصر من تفسير الآباء للفهم فقط «{excerpt}»")
        lines.append(line)
    refs = "\n".join(lines)
    parts = [
        "وضع الرد: مواساة مدعومة بمراجع.",
        "عندك المراجع دي فقط. استخدم ١-٣ منها بالشكل المكتوب جوه نصك، من غير ما تذكر نصها أو تشرحها كأنك بتقتبس:",
        "المعنى المختصر (إن وجد) للفهم فقط: استخدمه علشان تختار الآية المناسبة، وممنوع تقتبسه أو تنسبه لحد في ردك.",
        refs or "- لا توجد آيات متاحة في هذا الرد.",
    ]
    if sermons:
        tokens = " أو ".join(f"[[SERMON:{sermon.chunk_id}]]" for sermon in sermons)
        parts.append(
            f"وممكن تشير لعظة واحدة بالشكل ده لو مناسب: {tokens}. "
            "[[SERMON:id]] بيتحول لجملة اسمية بتبدأ بكلمة «عظة»، فاكتب قبله الحرف المناسب "
            "(زي «في [[SERMON:id]]» أو «ممكن تسمع [[SERMON:id]]») من غير ما تكتب «من» أو «لـ» تاني."
        )
    parts.append("لو مفيش مراجع مناسبة، طبّت الشعور وطمّن من غير أي إشارة لآية أو عظة.")
    return "\n".join(parts)


def build_prompt(
    *,
    decision: Decision,
    message: str,
    history: Sequence[dict],
    state: DetectedStateOut,
    verses: Sequence[VerseOut],
    sermons: Sequence[SermonOut],
    temperature: float,
    max_tokens: int,
) -> PromptBundle:
    if decision == "probe":
        task = PROBE_TASK
    elif decision == "crisis":
        task = CRISIS_TASK
    elif decision == "offtopic":
        task = OFFTOPIC_TASK
    else:
        task = _retrieve_task(verses, sermons)

    system = f"{BASE_SYSTEM}\n{task}"
    history_block = _history_block(history)
    user_parts: list[str] = []
    if history_block:
        user_parts.append("آخر جزء من الحوار:\n" + history_block)
    primary = state.primary_emotion
    if primary:
        user_parts.append(f"الحالة المقروءة: {AR_LABELS.get(primary, primary)}")
    user_parts.append("رسالة المستخدم دلوقتي:\n«" + message.strip() + "»")
    user = "\n\n".join(user_parts)

    return PromptBundle(
        mode=decision,
        system=system,
        user=user,
        temperature=temperature,
        max_tokens=max_tokens,
        verse_ids=tuple(verse.id for verse in verses) if decision == "retrieve" else (),
        sermon_ids=tuple(str(sermon.chunk_id) for sermon in sermons) if decision == "retrieve" else (),
        emotion_label_ar=AR_LABELS.get(primary, "") if primary else "",
    )


def build_query_text(message: str, history: Sequence[dict], *, max_chars: int = 400) -> str:
    """Retrieval query: prior user turns help resolve short follow-ups after a probe."""
    parts: list[str] = []
    for turn in list(history)[-4:]:
        if turn.get("role") == "user":
            sanitized = sanitize_history_text(str(turn.get("text", "")), limit=120)
            if sanitized:
                parts.append(sanitized)
    parts.append(message)
    return normalize_ar(" ".join(parts))[:max_chars]


# --------------------------------------------------------------------------------------
# Off-topic guard: clearly technical / sports / trivia asks are refused before retrieval.
# --------------------------------------------------------------------------------------
_CODING_HINTS: tuple[str, ...] = (
    "كود", "بايثون", "برمجه", "برمجة", "جافا", "سكريبت", "فانكشن", "كلاس", "دالة",
    "خوارزميه", "خوارزمية", "قاعده بيانات", "قاعدة بيانات", "داتا بيز", "اكتبلي كود",
    "اكتب كود", "شغل كود", "ويب سايت", "ابلكيشن", "python", "javascript", "react",
    "sql", "function", "api", "website",
)
_SPORTS_HINTS: tuple[str, ...] = (
    "ماتش", "كوره", "كورة", "الكوره", "مونديال", "كاس العالم", "كأس العالم",
    "بطوله", "بطولة", "دوري ابطال", "جول", "لاعب", "استاد", "ملعب", "تشامبيونز",
    "تصفيات", "مين هيكسب",
)
_TRIVIA_HINTS: tuple[str, ...] = (
    "عاصمه", "عاصمة", "جغرافيا", "رياضيات", "معادله", "معادلة", "معلومه عامه",
    "معلومة عامة", "مترجم", "ترجم", "translate", "امتحان رياضيات", "واجب رياضيات",
    "تاريخ مصر", "عدد سكان", "مساحه بلد",
)


def detect_off_topic(message: str) -> bool:
    """True for clearly off-topic requests that must short-circuit retrieval."""
    normalized = normalize_ar(message or "").lower()
    if not normalized:
        return False
    for hint in _CODING_HINTS + _SPORTS_HINTS + _TRIVIA_HINTS:
        if hint in normalized:
            return True
    return False


__all__ = [
    "BASE_SYSTEM",
    "CRISIS_TASK",
    "OFFTOPIC_TASK",
    "PROBE_TASK",
    "PromptBundle",
    "build_prompt",
    "build_query_text",
    "detect_off_topic",
    "sanitize_history_text",
]
