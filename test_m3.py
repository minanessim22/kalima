import asyncio, json, pytest
from pathlib import Path
import tagging as T

KNOWN = {"MAT-11-28", "PSA-23-1"}

def test_parse_drops_hallucinations():
    raw = json.dumps({"results": [{"id": 1, "emotion_tags": ["burnout", "bogus"], "topic_tags": ["hope", "x"],
                                   "verse_refs": ["MAT-11-28", "MAT-99-99", "junk"]}]})
    r = T.parse_results("```json\n" + raw + "\n```", {1}, KNOWN)[1]
    assert r["emotion_tags"] == ["burnout"] and r["topic_tags"] == ["hope"]
    assert r["linked_verse_ids"] == ["MAT-11-28"] and set(r["dropped_refs"]) == {"MAT-99-99", "junk"}

def test_missing_id_raises():
    with pytest.raises(ValueError):
        T.parse_results(json.dumps({"results": []}), {1}, KNOWN)

class FakeClient:
    def __init__(self): self.calls = 0; self.chat = self; self.completions = self
    async def create(self, **kw):
        self.calls += 1
        ids = [int(x) for x in __import__("re").findall(r"id=(\d+)", kw["messages"][1]["content"])]
        body = json.dumps({"results": [{"id": i, "emotion_tags": ["anxiety"], "topic_tags": ["hope"],
                                        "verse_refs": ["PSA-23-1"]} for i in ids]})
        class M: content = body
        class C: message = M
        class R: choices = [C]
        return R

def test_checkpoint_resume(tmp_path: Path):
    chunks = [{"id": i, "transcript": "نص"} for i in range(1, 6)]
    ck = tmp_path / "ck.jsonl"
    c1 = FakeClient()
    s = asyncio.run(T.tag_all(chunks, KNOWN, ck, client=c1, model="m", rpm=600, tpm=10**7, per_request=2, max_requests=1))
    assert s["ok"] == 2 and len(T.load_done(ck)) == 2
    c2 = FakeClient()
    asyncio.run(T.tag_all(chunks, KNOWN, ck, client=c2, model="m", rpm=600, tpm=10**7, per_request=2))
    assert len(T.load_done(ck)) == 5 and c2.calls == 2   # only the 3 remaining chunks (2 requests)
