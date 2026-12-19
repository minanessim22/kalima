"""Unit tests for st-takla commentary parsing, polite fetching and resume."""
from __future__ import annotations

import pytest

import ingest_commentaries as C


def test_parse_books_defaults_aliases_and_unknown():
    assert C.parse_books(None) == list(C.STARTER_BOOKS)
    assert C.parse_books("PSA,Proverbs,jhn,php") == ["psalms", "proverbs", "john", "philippians"]
    with pytest.raises(ValueError, match="unknown book"):
        C.parse_books("genesis")


def test_chapter_url_patterns_include_zero_padded_psalms():
    assert C.chapter_url("psalms", 1) == (
        "https://st-takla.org/bible/commentary/ar/ot/church-encyclopedia/psalms/chapter-001.html")
    assert C.chapter_url("matthew", 1).endswith("/matthew/chapter-01.html")
    assert C.chapter_url("philippians", 4).endswith("/philippians/chapter-04.html")


_HTML = """<html><body>
<div id="header">مقدمة الموقع <script>var x="ع 99 : noise";</script></div>
<div id="bodytext">
<h1>متى 1 - تفسير إنجيل متى</h1>
<p>1 كتاب ميلاد يسوع المسيح&nbsp;ابن داود</p>
<table><tr><td>صورة جميلة</td></tr></table>
<p>ع 1 : "كتاب ميلاد": أي جدول نسب، <b>هذا شرح</b> للآية الأولى.</p>
<p>ع 2 - 3 : أ) يلاحظ في هذه السلسلة تنازل الأنساب، وهذا شرح الآيتين.</p>
<p>(2)</p>
<p>نسب الملك وميلاده (ع 4-5):</p>
<p>4 وَهُوَ أَيْضًا فِي نَسَبٍ آخَرَ</p>
<p>ع 4 : يذكر النسب الثاني هنا.</p>
<p>ع 5 : خاتمة الشرح.</p>
</div>
<div id="footer">تابعنا على مواقع التواصل</div>
</body></html>"""


def test_parse_commentary_blocks_skips_noise_and_section_scripture():
    blocks = C.parse_commentary_blocks(_HTML)
    assert [(b.start_verse, b.end_verse) for b in blocks] == [(1, 1), (2, 3), (4, 4), (5, 5)]
    assert "جدول نسب" in blocks[0].text
    assert "هذا شرح" in blocks[0].text  # inline tags stripped, text preserved
    assert "تنازل الأنساب" in blocks[1].text
    assert "نسب الملك" not in blocks[1].text and "نَسَبٍ آخَرَ" not in blocks[1].text
    assert "مقدمة الموقع" not in " ".join(b.text for b in blocks)
    assert "تابعنا" not in " ".join(b.text for b in blocks)
    assert "صورة جميلة" not in " ".join(b.text for b in blocks)
    assert "النسب الثاني" in blocks[2].text and "خاتمة الشرح" in blocks[3].text


def test_decode_st_takla_uses_cp1256():
    raw = "سلام ونعمة".encode("cp1256")
    assert C.decode_st_takla(raw) == "سلام ونعمة"


class _Resp:
    def __init__(self, status, content=b"", headers=None):
        self.status_code = status
        self.content = content
        self.headers = headers or {}


class _Client:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def get(self, url):
        self.urls.append(url)
        if not self.responses:
            raise RuntimeError("no more fake responses")
        return self.responses.pop(0)


def test_polite_fetcher_retries_5xx_and_enforces_delay_between_requests():
    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(round(seconds, 3))
        now[0] += seconds

    client = _Client([_Resp(503), _Resp(200, "سلام".encode("cp1256")), _Resp(200, "رجاء".encode("cp1256"))])
    fetcher = C.PoliteFetcher(delay=1.5, max_retries=2, client=client, sleep=sleep, clock=lambda: now[0])
    assert fetcher.get("https://st-takla.org/a") == "سلام"
    assert fetcher.get("https://st-takla.org/b") == "رجاء"
    # 503 backoff 1.5s, then the fixed 1.5s request gap before the second URL
    assert sleeps == [1.5, 1.5]
    assert client.urls == ["https://st-takla.org/a", "https://st-takla.org/a", "https://st-takla.org/b"]


def test_polite_fetcher_honours_retry_after_and_gives_up():
    sleeps = []
    now = [0.0]
    def sleep(sec):
        sleeps.append(sec)
        now[0] += sec
    client = _Client([_Resp(429, headers={"Retry-After": "4"}), _Resp(429, headers={"Retry-After": "4"})])
    fetcher = C.PoliteFetcher(delay=1.5, max_retries=1, client=client, sleep=sleep,
                              clock=lambda: now[0])
    with pytest.raises(RuntimeError, match="HTTP 429"):
        fetcher.get("https://st-takla.org/x")
    assert sleeps == [4.0]  # one retry, honouring Retry-After (clock advances with sleep)


def test_checkpoint_append_load_and_resume(tmp_path):
    ckpt = tmp_path / "checkpoint.jsonl"
    assert C.load_checkpoint(ckpt) == set()
    C.append_checkpoint(ckpt, {"book": "MAT", "chapter": 1, "rows": 4})
    C.append_checkpoint(ckpt, {"book": "MAT", "chapter": 2, "rows": 3})
    with ckpt.open("a", encoding="utf-8") as handle:
        handle.write("{torn json")  # simulated disconnect mid-line
    assert C.load_checkpoint(ckpt) == {"MAT:1", "MAT:2"}


def test_ingest_skips_checkpointed_chapter_without_fetching(monkeypatch, tmp_path):
    # No DB here: monkeypatch connect/schema/upsert and ensure the completed chapter is not fetched.
    fetched = []

    class FakeFetcher:
        def get(self, url):
            fetched.append(url)
            return _HTML

        def close(self):
            pass

    class FakeConn:
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def execute(self, sql, params=None):
            class _R:
                def fetchall(self_inner): return [("MAT-1-1", 1, 1)]
            return _R()
        def cursor(self): return self
        def commit(self): pass
        def rollback(self): pass

    monkeypatch.setenv("DATABASE_URL", "postgresql://unused/db")
    monkeypatch.setattr(C, "ensure_commentary_schema", lambda conn: None)
    monkeypatch.setattr(C, "upsert_father", lambda conn: 7)
    import psycopg
    monkeypatch.setattr(psycopg, "connect", lambda dsn: FakeConn())
    C.append_checkpoint(tmp_path / "checkpoint.jsonl", {"book": "MAT", "chapter": 1, "rows": 1})
    report = C.ingest_commentaries(["matthew"], work_dir=tmp_path, dsn="postgresql://unused/db",
                                    fetcher=FakeFetcher())
    assert report["skipped"] == ["MAT:1"]
    assert report["ok"] == [] and fetched == []
    assert report["failed"] == []
