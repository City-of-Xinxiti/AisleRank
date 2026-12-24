from alembic import op

revision = "rank_stage6"
down_revision = "rank_ads_v2"


def upgrade():
    op.execute("""
    ALTER TABLE rank_activity ADD COLUMN dwell_ms int check(dwell_ms between 1 and 1800000);
    ALTER TABLE commerce_metrics ADD COLUMN prompt_version text;
    CREATE TABLE tool_quota(actor text primary key, minute bigint not null, used int not null);
    CREATE INDEX tool_audit_time on rank_audit(ts desc) where action='tool';
    CREATE TABLE client_errors(actor text,minute bigint,kind text,code text,version text,
        primary key(actor,minute,kind,code,version));
    CREATE INDEX client_errors_minute on client_errors(minute);
    CREATE TABLE experiment_lists(request text primary key, assigned jsonb not null, served text,
       surface text, visitor text,created timestamptz default now());
    CREATE INDEX experiment_time on experiment_lists(created);
    """)
