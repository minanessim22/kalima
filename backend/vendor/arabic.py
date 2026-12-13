"""Arabic normalization + canonical verse IDs. Normalized text is for SEARCH ONLY;
verses shown to users always come verbatim from `text_diacritized`."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_ALEF = re.compile(r"[\u0622\u0623\u0625\u0671]")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_ar(text: str, *, fold_ta_marbuta: bool = False) -> str:
    """Strip diacritics/tatweel, unify alef/yaa/alef-maqsura, digits, punctuation."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    t = unicodedata.normalize("NFKC", text)
    t = _TASHKEEL.sub("", t).replace(_TATWEEL, "")
    t = _ALEF.sub("\u0627", t)
    t = t.replace("\u0649", "\u064A").replace("\u06CC", "\u064A")  # ى ی -> ي
    t = t.replace("\u06A9", "\u0643")                              # ک -> ك
    if fold_ta_marbuta:
        t = t.replace("\u0629", "\u0647")                          # ة -> ه
    t = t.translate(_ARABIC_DIGITS)
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip()


_BOOK_CODE = re.compile(r"^[A-Z0-9]{3}$")


@dataclass(frozen=True, slots=True)
class VerseRef:
    book: str
    chapter: int
    verse: int

    def __post_init__(self) -> None:
        if not _BOOK_CODE.match(self.book):
            raise ValueError(f"bad book code: {self.book!r}")
        if self.chapter < 1 or self.verse < 1:
            raise ValueError("chapter/verse must be >= 1")

    @property
    def id(self) -> str:
        return f"{self.book}-{self.chapter}-{self.verse}"

    @classmethod
    def parse(cls, verse_id: str) -> "VerseRef":
        try:
            book, ch, v = verse_id.split("-")
            return cls(book, int(ch), int(v))
        except ValueError as e:
            raise ValueError(f"bad verse id: {verse_id!r}") from e


if __name__ == "__main__":
    assert normalize_ar("تَعَالَوْا إِلَيَّ يَا جَمِيعَ الْمُتْعَبِينَ") == "تعالوا الي يا جميع المتعبين"
    assert VerseRef.parse("MAT-11-28").id == "MAT-11-28"
    print("ok")
