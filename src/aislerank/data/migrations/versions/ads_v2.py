from alembic import op

revision = "rank_ads_v2"
down_revision = "rank_commerce"


def upgrade():
    op.execute("""
    ALTER TABLE ad_delivery ALTER COLUMN price TYPE numeric(22,3),
        ADD COLUMN billing text not null default 'cpc',
        ADD COLUMN clicked timestamptz,
        ADD COLUMN pricing text not null default 'legacy',
        ADD COLUMN forecasts jsonb;
    UPDATE ad_delivery SET clicked=charged WHERE charged IS NOT NULL;
    CREATE TABLE ad_trials(request text primary key,visitor text,control boolean not null,
        experiment text not null,created timestamptz default now());
    CREATE INDEX ad_trial_actor ON ad_trials(visitor,created);
    CREATE INDEX rank_item_clock ON rank_activity(item,ts);
    CREATE INDEX rank_user_clock ON rank_activity(visitor,ts);
    CREATE INDEX ad_history ON ad_delivery(ad_id,created);
    """)
