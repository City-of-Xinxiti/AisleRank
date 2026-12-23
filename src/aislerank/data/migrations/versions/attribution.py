from alembic import op

revision = "rank_attribution"
down_revision = "rank_v5"


def upgrade():
    op.execute("""
    ALTER TABLE rank_lists ADD COLUMN session_id text, ADD COLUMN trace_id text, ADD COLUMN assignments jsonb;
    ALTER TABLE rank_activity ADD COLUMN session_id text, ADD COLUMN trace_id text, ADD COLUMN assignments jsonb;
    """)


def downgrade():
    for table in ("rank_lists", "rank_activity"):
        for name in ("session_id", "trace_id", "assignments"):
            op.drop_column(table, name)
