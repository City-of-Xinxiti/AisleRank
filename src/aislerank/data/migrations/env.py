from alembic import context

with context.config.attributes["engine"].begin() as conn:
    context.configure(connection=conn, version_table="rank_schema_version")
    context.run_migrations()
