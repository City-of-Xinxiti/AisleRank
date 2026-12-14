"""spark-submit spark_features.py input.parquet output_dir"""

import sys

from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("rank-hourly").getOrCreate()
spark.conf.set("spark.sql.session.timeZone", "UTC")
spark.read.parquet(sys.argv[1]).createOrReplaceTempView("events")
spark.sql("""
WITH raw AS (
SELECT *,ts-pmod(ts,3600) AS bucket,row_number() over(partition by event_id order by received) AS rn
FROM events)
SELECT user_id, timestamp_seconds(bucket+4200) AS event_timestamp,
sum(if(kind='click',1,0)) AS clicks, sum(if(kind='impression',1,0)) AS impressions
FROM raw WHERE rn=1 AND received<bucket+4200
GROUP BY user_id,bucket
""").write.mode("overwrite").parquet(sys.argv[2])
spark.stop()
