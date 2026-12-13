"""bge-m3 embeddings -> Supabase halfvec(1024), HNSW build, and a retrieval smoke test."""
from __future__ import annotations
import logging
from arabic import normalize_ar

log = logging.getLogger("embed")
TARGETS = {"verses": ("id", "text_normalized"), "sermon_chunks": ("id", "transcript_normalized")}


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-m3", device="cuda" if torch.cuda.is_available() else "cpu")
    if m.device.type == "cuda":
        m.half()
    m.max_seq_length = 1024   # 450-word chunks fit; default is 8192 (wastes VRAM)
    return m


def _lit(vec) -> str:
    return "[" + ",".join(f"{x:.6g}" for x in vec) + "]"


def embed_table(dsn: str, model, table: str, batch: int = 64) -> int:
    import psycopg
    if table not in TARGETS:
        raise ValueError(table)
    idc, txtc = TARGETS[table]
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(f"select {idc}, {txtc} from {table} where embedding is null and {txtc} <> ''").fetchall()
        rows.sort(key=lambda r: len(r[1]))           # similar lengths per batch = faster, less padding
        log.info("%s: %d rows to embed", table, len(rows))
        for s in range(0, len(rows), batch):
            part = rows[s:s + batch]
            vecs = model.encode([r[1] for r in part], batch_size=batch, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
            with conn.cursor() as cur:
                cur.executemany(f"update {table} set embedding=%s::halfvec where {idc}=%s",
                                [(_lit(v), r[0]) for v, r in zip(vecs, part)])
            conn.commit()                              # resumable: rerun skips embedded rows
            if (s // batch) % 20 == 0:
                log.info("%s: %d/%d", table, min(s + batch, len(rows)), len(rows))
    return len(rows)


def drop_hnsw(dsn: str) -> None:
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as c:
        c.execute("drop index if exists verses_hnsw"); c.execute("drop index if exists chunks_hnsw")


def build_hnsw(dsn: str) -> None:
    """Use the DIRECT or session-pooler connection string (not the transaction pooler)."""
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as c:
        c.execute("set statement_timeout = 0")
        try:
            c.execute("set maintenance_work_mem = '128MB'")
        except psycopg.Error as e:
            log.warning("could not raise maintenance_work_mem: %s", e)
        c.execute("create index if not exists verses_hnsw on verses using hnsw "
                  "(embedding halfvec_cosine_ops) with (m=16, ef_construction=64)")
        c.execute("create index if not exists chunks_hnsw on sermon_chunks using hnsw "
                  "(embedding halfvec_cosine_ops) with (m=16, ef_construction=64)")


def search(dsn: str, model, query: str, k: int = 5) -> dict:
    import psycopg
    q = _lit(model.encode([normalize_ar(query)], normalize_embeddings=True)[0])
    with psycopg.connect(dsn) as c:
        c.execute("set hnsw.ef_search = 64")
        v = c.execute("select id, text_diacritized, 1-(embedding <=> %s::halfvec) s from verses "
                      "where embedding is not null order by embedding <=> %s::halfvec limit %s", (q, q, k)).fetchall()
        s = c.execute("select se.title, k.start_sec, k.emotion_tags, 1-(k.embedding <=> %s::halfvec) sc "
                      "from sermon_chunks k join sermons se on se.id=k.sermon_id "
                      "where k.embedding is not null order by k.embedding <=> %s::halfvec limit %s",
                      (q, q, k)).fetchall()
    return {"verses": v, "sermons": s}
