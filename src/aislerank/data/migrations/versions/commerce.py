from alembic import op

revision = "rank_commerce"
down_revision = "rank_attribution"


def upgrade():
    op.execute("""
    CREATE TABLE shoppers(id text primary key,email text unique not null,password text not null,role text not null default 'shopper',created timestamptz default now(),favorites jsonb default '[]',cart jsonb default '[]');
    CREATE TABLE logins(id text primary key,owner text references shoppers on delete cascade,expires timestamptz not null);
    CREATE INDEX login_owner ON logins(owner);
    CREATE TABLE campaigns(id text primary key,owner text references shoppers on delete cascade,name text not null,status text not null,starts bigint,ends bigint,daily bigint,hourly bigint);
    CREATE TABLE ad_groups(id text primary key,campaign text references campaigns on delete cascade,target jsonb,bid bigint,cap int);
    CREATE TABLE creatives(id text primary key,group_id text references ad_groups on delete cascade,item text,dataset text,line text,brand text,category text,title text);
    CREATE INDEX ad_product ON creatives(item);
    CREATE TABLE ad_delivery(request text primary key,ad_id text,campaign text,visitor text,position int,price bigint,created timestamptz default now(),seen timestamptz,charged timestamptz,reason text,mode text);
    CREATE INDEX ad_pacing ON ad_delivery(campaign,created);
    CREATE INDEX ad_frequency ON ad_delivery(visitor,ad_id,created);
    CREATE TABLE retention(kind text primary key,days int not null);
    CREATE TABLE commerce_metrics(id text primary key,created timestamptz default now(),surface text,version text,category text,actor text,latency float,items int,slot boolean,served boolean,successful boolean,cost bigint, fallback boolean default false, mode text default 'off');
    CREATE TABLE offline_metrics(surface text,version text,category text,metric text,value double precision,created timestamptz default now(),primary key(surface,version,category,metric));
    CREATE TABLE attributed_orders(order_id text primary key,request text,position int,paid timestamptz,cents bigint check(cents>=0));
    CREATE INDEX order_request ON attributed_orders(request);
    CREATE INDEX commerce_time ON commerce_metrics(created);
    ALTER TABLE rank_activity ADD COLUMN ad_id text, ADD COLUMN campaign_id text;
    CREATE TABLE IF NOT EXISTS chats(owner text,sid text,state text,primary key(owner,sid));
    CREATE TABLE IF NOT EXISTS preferences(owner text primary key,items text);
    CREATE TABLE IF NOT EXISTS preference_metadata(owner text primary key,records text);
    CREATE TABLE IF NOT EXISTS checkpoints(owner text,sid text,signature text,saved integer,plan text,primary key(owner,sid));
    ALTER TABLE chats ADD COLUMN IF NOT EXISTS updated timestamptz default now();
    CREATE INDEX rank_activity_request ON rank_activity(request,visitor);
    CREATE FUNCTION touch_chat() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.updated=now(); RETURN NEW; END $$;
    CREATE TRIGGER chat_time BEFORE UPDATE OF state ON chats FOR EACH ROW WHEN ((NEW.state::jsonb - 'receipts') IS DISTINCT FROM (OLD.state::jsonb - 'receipts')) EXECUTE FUNCTION touch_chat();
    """)
