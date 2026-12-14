-- Run in Flink SQL Client with the Kafka SQL connector.
SET 'table.local-time-zone' = 'UTC';
CREATE TABLE feedback (
  event_id STRING, user_id STRING, kind STRING, ts BIGINT, received BIGINT,
  arrival AS TO_TIMESTAMP_LTZ(received,0),
  WATERMARK FOR arrival AS arrival - INTERVAL '10' MINUTE
) WITH (
  'connector'='kafka','topic'='aisle-feedback',
  'properties.bootstrap.servers'='kafka:9092',
  'properties.group.id'='rank-features-v4','scan.startup.mode'='earliest-offset','format'='json'
);
CREATE TABLE hourly (
  user_id STRING, bucket BIGINT, kind STRING, total BIGINT,
  PRIMARY KEY (user_id,bucket,kind) NOT ENFORCED
) WITH (
  'connector'='upsert-kafka','topic'='aisle-hourly',
  'properties.bootstrap.servers'='kafka:9092',
  'key.format'='json','value.format'='json'
);
INSERT INTO hourly
SELECT user_id, ts - MOD(ts,3600), kind, COUNT(DISTINCT event_id)
FROM feedback
WHERE received < ts - MOD(ts,3600) + 4200
GROUP BY user_id, ts - MOD(ts,3600), kind;
