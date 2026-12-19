"""Classical Arabic query expansion for Jina embedding (retrieval.query).

Colloquial Egyptian ("غلطت كتير ومش هيسامحني") embeds poorly against the
Smith & Van Dyck Arabic stored in Supabase. Instead of embedding the raw message,
we translate the detected emotion/need into short, Classical/Biblical pastoral
themes (mercy, hope, God's nearness, comfort). The original message is still used
for PostgreSQL FTS, so the fallback path is untouched.
"""
from __future__ import annotations

from collections.abc import Sequence

# English emotion/need labels -> classical Arabic search themes. Kept compact so the
# Jina retrieval.query embedding stays focused and cheap.
CLASSICAL_THEMES: dict[str, str] = {
    "burnout": "راحة الله للمتعبين قوة الله للمنهكين",
    "grief": "تعزية الله للحزانى رجاء القيامة",
    "anxiety": "سلام الله وطمأنينة القلب الثقة في عناية الله",
    "guilt": "رحمة الله وغفرانه للتائب محبة الله وقبول الخاطئ",
    "loneliness": "معية الله والقرب منه الله لا يترك ولا يهمل",
    "anger": "سلام القلب والصفح عن الآخرين",
    "confusion": "حكمة الله وهدايته في الحيرة",
    "gratitude": "شكر الله على نعمه وبركاته",
    "comfort": "تعزية الله وحنانه للقلب المجروح",
    "reassurance": "طمأنينة الله وأمانة وعوده",
    "guidance": "هداية الله وإرشاده في الطريق",
    "reflection": "التأمل في محبة الله ومراحمه",
}

DEFAULT_THEME = "رحمة الله محبة الله عناية الله"


def build_classical_query(message: str, emotions: Sequence[str] = (),
                          needs: Sequence[str] = ()) -> str:
    """Return a short Classical Arabic search query from the detected signal.

    Only the pastoral themes are embedded; the colloquial message is intentionally
    left out so literal-word matches against harsh verses do not dominate the vector.
    """
    themes: list[str] = []
    for label in (*emotions, *needs):
        theme = CLASSICAL_THEMES.get(str(label).strip().lower())
        if theme and theme not in themes:
            themes.append(theme)
    if not themes:
        themes.append(DEFAULT_THEME)
    # ``message`` participates only as a tie-breaker when no theme was detected; the
    # themes above are the primary retrieval signal. The raw message still drives FTS.
    return "، ".join(themes)


__all__ = ["CLASSICAL_THEMES", "DEFAULT_THEME", "build_classical_query"]
