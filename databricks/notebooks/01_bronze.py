# Databricks notebook source
from pyspark.sql import functions as F

CATALOG = spark.sql("SELECT current_catalog()").first()[0]
S = f"{CATALOG}.ercot"
RAW = f"/Volumes/{CATALOG}/ercot/raw"
CKPT = f"/Volumes/{CATALOG}/ercot/checkpoints"

def load_bronze(folder, table):
    (spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("header", True)
        .option("cloudFiles.schemaLocation", f"{CKPT}/{table}/schema")
        .load(f"{RAW}/{folder}/")
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_ingested_at", F.current_timestamp())
        .writeStream
        .option("checkpointLocation", f"{CKPT}/{table}")
        .trigger(availableNow=True)
        .toTable(f"{S}.{table}")
        .awaitTermination())

load_bronze("load", "bronze_load")
load_bronze("weather", "bronze_weather")

for t in ["bronze_load", "bronze_weather"]:
    print(t, spark.table(f"{S}.{t}").count())