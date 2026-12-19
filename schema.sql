-- Milestone 1: canonical schema (Supabase PostgreSQL + pgvector >= 0.7 for halfvec)
create extension if not exists vector;

create table if not exists books (
  code        text primary key,            -- e.g. MAT
  name_ar     text not null,
  testament   text not null check (testament in ('OT','NT')),
  book_order  int  not null unique
);

create table if not exists verses (
  id               text primary key,       -- canonical: MAT-11-28
  book_code        text not null references books(code),
  chapter          int  not null check (chapter > 0),
  verse_num        int  not null check (verse_num > 0),
  text_diacritized text not null,          -- shown to user, never altered
  text_normalized  text not null,          -- for search only
  embedding        halfvec(1024),
  fts              tsvector generated always as (to_tsvector('simple', text_normalized)) stored,
  unique (book_code, chapter, verse_num),
  check (id = book_code || '-' || chapter || '-' || verse_num)
);

create table if not exists fathers (
  id      serial primary key,
  name_ar text not null unique,
  era     text
);

create table if not exists commentaries (
  id          bigserial primary key,
  verse_id    text not null references verses(id) on delete cascade,
  father_id   int  not null references fathers(id),
  source_book text,
  content     text not null,
  source_url  text
);
create index if not exists commentaries_verse_idx on commentaries(verse_id);

create table if not exists speakers (
  id      serial primary key,
  name_ar text not null unique
);

create table if not exists sermons (
  id           bigserial primary key,
  speaker_id   int references speakers(id),
  title        text not null,
  audio_url    text,                       -- nullable: YouTube-only sermons have no R2 audio
  duration_sec int  not null check (duration_sec > 0),
  source_url   text,
  youtube_id   text unique,
  language     text not null default 'ar-EG',
  transcript_status text not null default 'pending'
);

create table if not exists sermon_chunks (
  id               bigserial primary key,
  sermon_id        bigint not null references sermons(id) on delete cascade,
  start_sec        numeric not null,
  end_sec          numeric not null,
  transcript       text not null,
  emotion_tags     text[] not null default '{}',
  topic_tags       text[] not null default '{}',
  linked_verse_ids text[] not null default '{}',
  embedding        halfvec(1024),
  fts              tsvector generated always as (to_tsvector('simple', transcript)) stored,
  check (end_sec > start_sec)
);

-- Indexes (create AFTER bulk loading embeddings)
create index if not exists verses_fts_idx on verses using gin (fts);
create index if not exists chunks_fts_idx on sermon_chunks using gin (fts);
create index if not exists chunks_emotion_idx on sermon_chunks using gin (emotion_tags);
create index if not exists verses_hnsw on verses using hnsw (embedding halfvec_cosine_ops);
create index if not exists chunks_hnsw on sermon_chunks using hnsw (embedding halfvec_cosine_ops);

-- Lock down: backend uses service key; clients never hit the DB directly.
alter table verses enable row level security;
alter table commentaries enable row level security;
alter table sermons enable row level security;
alter table sermon_chunks enable row level security;
