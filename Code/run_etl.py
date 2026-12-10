import os
from io import StringIO
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
SQL_FILE = BASE / "database" / "database.sql"
DB_URL = os.getenv(
    "NETWORK_DB_URL",
    "postgresql+psycopg2://postgres@127.0.0.1:5432/network_anomaly_db",
)

COLUMNS = [
    'id',
    'dur',
    'proto',
    'service',
    'state',
    'spkts',
    'dpkts',
    'sbytes',
    'dbytes',
    'rate',
    'sttl',
    'dttl',
    'sload',
    'dload',
    'sloss',
    'dloss',
    'sinpkt',
    'dinpkt',
    'sjit',
    'djit',
    'swin',
    'stcpb',
    'dtcpb',
    'dwin',
    'tcprtt',
    'synack',
    'ackdat',
    'smean',
    'dmean',
    'trans_depth',
    'response_body_len',
    'ct_srv_src',
    'ct_state_ttl',
    'ct_dst_ltm',
    'ct_src_dport_ltm',
    'ct_dst_sport_ltm',
    'ct_dst_src_ltm',
    'is_ftp_login',
    'ct_ftp_cmd',
    'ct_flw_http_mthd',
    'ct_src_ltm',
    'ct_srv_dst',
    'is_sm_ips_ports',
    'attack_cat',
    'label',
]


def connect_db():
    return create_engine(DB_URL)


def read_data(filename, expected_rows):
    df = pd.read_csv(RAW / filename)

    if set(df.columns) != set(COLUMNS) or len(df.columns) != len(COLUMNS):
        raise ValueError(f"Unexpected columns in {filename}")
    if len(df) != expected_rows:
        raise ValueError(f"Unexpected row count in {filename}: {len(df)}")
    if df.isna().any().any():
        raise ValueError(f"Missing values found in {filename}")
    if not df["id"].is_unique:
        raise ValueError(f"Duplicate IDs found in {filename}")
    if not df["label"].isin([0, 1]).all():
        raise ValueError(f"Invalid labels in {filename}")
    if not df["label"].eq(df["attack_cat"].ne("Normal").astype(int)).all():
        raise ValueError(f"Inconsistent attack categories and labels in {filename}")

    # Preserve the original data, including repeated predictor records.
    return df[COLUMNS]


def create_tables(conn):
    # psycopg2 can execute this fixed, trusted SQL file as a batch.
    with conn.connection.driver_connection.cursor() as cursor:
        cursor.execute(SQL_FILE.read_text(encoding="utf-8"))


def load_partition(conn, df, split):
    # COPY loads a DataFrame efficiently without creating a temporary file.
    data = df.assign(dataset_split=split)[["dataset_split"] + COLUMNS]
    buffer = StringIO()
    data.to_csv(buffer, index=False, header=False)
    buffer.seek(0)

    columns = ", ".join(data.columns)
    with conn.connection.driver_connection.cursor() as cursor:
        cursor.copy_expert(
            f"COPY network_traffic ({columns}) FROM STDIN WITH (FORMAT CSV)",
            buffer,
        )


def verify_database(conn):
    counts = dict(conn.execute(text("""
        SELECT dataset_split, COUNT(*)
        FROM network_traffic GROUP BY dataset_split
    """)).all())
    expected = {"train": 175341, "test": 82332}
    if counts != expected:
        raise ValueError(f"Database row counts do not match: {counts}")
    print(f"Training records: {counts['train']}")
    print(f"Testing records: {counts['test']}")
    print("Total records:", sum(counts.values()))


def run_etl():
    print("=== Reading and validating CSV files ===")
    train_df = read_data("UNSW_NB15_training-set.csv", 175341)
    test_df = read_data("UNSW_NB15_testing-set.csv", 82332)

    engine = connect_db()
    try:
        # One transaction: any error rolls back both partition loads.
        with engine.begin() as conn:
            print("=== Creating tables and views ===")
            create_tables(conn)

            # Replace only this project's table contents. Safe to rerun;
            # if loading fails, the previous contents are restored.
            conn.execute(text("TRUNCATE TABLE network_traffic"))

            print("=== Loading training records ===")
            load_partition(conn, train_df, "train")
            print("=== Loading testing records ===")
            load_partition(conn, test_df, "test")
            print("=== Verifying database ===")
            verify_database(conn)
        print("=== ETL completed successfully ===")
    finally:
        engine.dispose()


if __name__ == "__main__":
    run_etl()
