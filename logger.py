"""Log every question/answer to PostgreSQL (if DATABASE_URL is set) or SQLite."""
import json
import os
import sqlite3
import time

DB_PATH = "data/logs.db"

COLUMNS = "ts, question, answer, sources, best_distance, llm_called, latency_ms"

SQLITE_DDL = """CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT,
    question TEXT,
    answer TEXT,
    sources TEXT,
    best_distance REAL,
    llm_called INTEGER,
    latency_ms INTEGER
)"""

PG_DDL = """CREATE TABLE IF NOT EXISTS logs (
    id SERIAL PRIMARY KEY,
    ts TEXT,
    question TEXT,
    answer TEXT,
    sources TEXT,
    best_distance DOUBLE PRECISION,
    llm_called INTEGER,
    latency_ms INTEGER
)"""


def _insert_postgres(url, row):
    import psycopg2  # imported here so local SQLite runs need no driver

    conn = psycopg2.connect(url, connect_timeout=5)
    try:
        with conn, conn.cursor() as cur:  # commit on success, rollback on error
            cur.execute(PG_DDL)
            cur.execute(
                f"INSERT INTO logs ({COLUMNS}) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                row,
            )
    finally:
        conn.close()


def _insert_sqlite(row):
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            conn.execute(SQLITE_DDL)
            conn.execute(
                f"INSERT INTO logs ({COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                row,
            )
    finally:
        conn.close()


def log_qa(question, result, latency_ms):
    """Insert one row. Never let a logging error break the API."""
    try:
        row = (
            time.strftime("%Y-%m-%d %H:%M:%S"),
            question,
            result["answer"],
            json.dumps(result["sources"], ensure_ascii=False),
            result["best_distance"],
            int(result["llm_called"]),
            latency_ms,
        )
        url = os.getenv("DATABASE_URL")
        if url:
            _insert_postgres(url, row)
        else:
            _insert_sqlite(row)
    except Exception as e:
        print("log error:", e)