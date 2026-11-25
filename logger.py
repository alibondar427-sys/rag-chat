"""Log every question/answer to SQLite (to be swapped for PostgreSQL later)."""
import json
import sqlite3
import time

DB_PATH = "data/logs.db"


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            question TEXT,
            answer TEXT,
            sources TEXT,
            best_distance REAL,
            llm_called INTEGER,
            latency_ms INTEGER
        )"""
    )
    return conn


def log_qa(question, result, latency_ms):
    """Insert one row. Never let a logging error break the API."""
    try:
        with _conn() as conn:
            conn.execute(
                "INSERT INTO logs (ts, question, answer, sources, best_distance, llm_called, latency_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    question,
                    result["answer"],
                    json.dumps(result["sources"], ensure_ascii=False),
                    result["best_distance"],
                    int(result["llm_called"]),
                    latency_ms,
                ),
            )
    except Exception as e:
        print("log error:", e)