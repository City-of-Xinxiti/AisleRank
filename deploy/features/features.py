import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Int64

visitor = Entity(name="visitor", join_keys=["user_id"], value_type=ValueType.STRING)
hourly = FeatureView(
    name="rank_hourly",
    entities=[visitor],
    ttl=timedelta(hours=1),
    schema=[Field(name="clicks", dtype=Int64), Field(name="impressions", dtype=Int64)],
    source=FileSource(
        path=os.getenv("RANK_HOURLY_PATH", "/warehouse/hourly"), timestamp_field="event_timestamp"
    ),
)
