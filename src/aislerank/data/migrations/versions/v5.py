from alembic import op

revision = "rank_v5"
down_revision = None


def upgrade():
    op.execute("""
    CREATE TABLE rank_lists(
      id text primary key, visitor text not null, catalog text not null, strategy text not null,
      query text, cards jsonb not null, created timestamptz default now());
    CREATE INDEX rank_lists_created ON rank_lists(created);
    CREATE TABLE rank_activity(
      id text primary key, visitor text not null, item text not null, kind text not null,
      ts bigint not null, request text not null, position int not null, received bigint not null,
      experiment text, catalog text, source text, line text, vector jsonb, origin text not null);
    CREATE INDEX rank_recent ON rank_activity(visitor,ts DESC) WHERE kind!='impression';
    CREATE TABLE rank_outbox(
      id text primary key references rank_activity(id), attempts int default 0,
      due timestamptz default now(), sent timestamptz, dead boolean default false);
    CREATE INDEX rank_pending ON rank_outbox(due) WHERE sent IS NULL;
    CREATE TABLE rank_profiles(visitor text primary key, generation bigint not null);
    CREATE TABLE rank_audit(id bigserial primary key, ts timestamptz default now(),
      action text not null, details jsonb not null);
    """)
