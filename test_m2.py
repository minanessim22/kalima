import json, tempfile, pathlib, pytest
from chunking import Segment, chunk_segments
from ingest_bible import load_and_validate, ValidationError

def test_chunk_bounds():
    segs = [Segment(i*5, i*5+5, " ".join(["كلمة"]*40)) for i in range(40)]
    ch = chunk_segments(segs)
    assert all(len(c.text.split()) <= 450 for c in ch)
    assert all(len(c.text.split()) >= 150 for c in ch)
    assert ch[0].start_sec == 0 and ch[-1].end_sec == 200

def _w(recs):
    p = pathlib.Path(tempfile.mkdtemp()) / "b.json"; p.write_text(json.dumps(recs), encoding="utf-8"); return p

def test_bible_ok_and_dupe():
    ok = [{"book_code":"MAT","chapter":11,"verse":28,"text_diacritized":"تَعَالَوْا إِلَيَّ"}]
    v = load_and_validate(_w(ok))
    assert v[0].id == "MAT-11-28" and v[0].text_normalized == "تعالوا الي"
    with pytest.raises(ValidationError):
        load_and_validate(_w(ok + ok))
    with pytest.raises(ValidationError):
        load_and_validate(_w([{"book_code":"XXX","chapter":1,"verse":1,"text_diacritized":"ا"}]))
