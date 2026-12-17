-- Supabase 대시보드 → SQL Editor 에 전체를 붙여넣고 Run
-- 누구나 읽고 새 기록을 추가할 수 있고, 고치거나 지우는 것은 대시보드에서만 가능
create table public.records (
  id uuid primary key default gen_random_uuid(),
  nickname text not null check (char_length(nickname) between 1 and 24),
  total int not null check (total between 0 and 10000),
  length text not null check (char_length(length) <= 12),
  alerts jsonb not null check (jsonb_typeof(alerts) = 'array' and pg_column_size(alerts) <= 50000),
  created_at timestamptz not null default now()
);

create index records_total_idx on public.records (total desc, created_at);

alter table public.records enable row level security;
create policy "read" on public.records for select to anon using (true);
create policy "insert" on public.records for insert to anon with check (true);

revoke all on public.records from anon, authenticated;
grant select on public.records to anon;
grant insert (nickname, total, length, alerts) on public.records to anon;
