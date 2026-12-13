-- Milestone 2 migration: multi-source support, sermon metadata, search fix, RLS.
alter table speakers add column if not exists slug text unique;
alter table fathers  add column if not exists slug text unique;

alter table sermons
  add column if not exists source_url text,
  add column if not exists youtube_id text unique,
  add column if not exists language text not null default 'ar-EG',
  add column if not exists transcript_status text not null default 'pending'
    check (transcript_status in ('pending','transcribed','reviewed'));

-- FTS must run on NORMALIZED text (alef/yaa variants), same as verses.
alter table sermon_chunks drop column if exists fts;
alter table sermon_chunks add column if not exists transcript_normalized text not null default '';
alter table sermon_chunks add column fts tsvector
  generated always as (to_tsvector('simple', transcript_normalized)) stored;
create index if not exists chunks_fts_idx on sermon_chunks using gin (fts);

-- Seeds (slugs are stable keys used by ingestion scripts)
insert into speakers (slug, name_ar) values ('fr_boulos_george', 'أبونا بولس جورج')
  on conflict (name_ar) do update set slug = excluded.slug;
insert into fathers (slug, name_ar) values
  ('fr_tadros_malaty',  'أبونا تادرس يعقوب ملطي'),
  ('fr_antonios_fikry', 'القمص أنطونيوس فكري')
  on conflict (name_ar) do update set slug = excluded.slug;

-- RLS: enabled on every table. NO public policies on purpose: the backend uses
-- the service_role key (bypasses RLS); the anon key can read nothing.
alter table books    enable row level security;
alter table fathers  enable row level security;
alter table speakers enable row level security;
