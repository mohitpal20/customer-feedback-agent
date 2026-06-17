from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from agents.common import FeedbackRecord


class SQLiteManager:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or os.getenv("DATABASE_PATH", "data/feedback.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    customer_name TEXT,
                    channel TEXT,
                    location TEXT,
                    feedback TEXT NOT NULL,
                    clean_text TEXT NOT NULL,
                    date TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis (
                    feedback_id TEXT PRIMARY KEY,
                    sentiment TEXT,
                    confidence REAL,
                    sentiment_reasoning TEXT,
                    topics TEXT,
                    category TEXT,
                    category_reasoning TEXT,
                    priority TEXT,
                    priority_score INTEGER,
                    priority_reasoning TEXT,
                    recommendation TEXT,
                    owner TEXT,
                    next_steps TEXT,
                    analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(feedback_id) REFERENCES feedback(feedback_id)
                )
                """
            )

    def insert_feedback_records(self, records: Iterable[FeedbackRecord]) -> int:
        rows = [record.model_dump() for record in records]
        with self.connection() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO feedback
                (feedback_id, customer_name, channel, location, feedback, clean_text, date)
                VALUES (:feedback_id, :customer_name, :channel, :location, :feedback, :clean_text, :date)
                """,
                rows,
            )
        return len(rows)

    def upsert_analysis(self, result: dict[str, Any]) -> None:
        payload = dict(result)
        payload["topics"] = json.dumps(payload.get("topics", []))
        payload["next_steps"] = json.dumps(payload.get("next_steps", []))
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analysis
                (feedback_id, sentiment, confidence, sentiment_reasoning, topics, category,
                 category_reasoning, priority, priority_score, priority_reasoning,
                 recommendation, owner, next_steps)
                VALUES
                (:feedback_id, :sentiment, :confidence, :sentiment_reasoning, :topics, :category,
                 :category_reasoning, :priority, :priority_score, :priority_reasoning,
                 :recommendation, :owner, :next_steps)
                """,
                payload,
            )

    def fetch_analysis(self) -> pd.DataFrame:
        with self.connection() as conn:
            df = pd.read_sql_query(
                """
                SELECT f.feedback_id, f.customer_name, f.channel, f.location, f.feedback, f.date,
                       a.sentiment, a.confidence, a.sentiment_reasoning, a.topics,
                       a.category, a.category_reasoning, a.priority, a.priority_score,
                       a.priority_reasoning, a.recommendation, a.owner, a.next_steps, a.analyzed_at
                FROM feedback f
                LEFT JOIN analysis a ON f.feedback_id = a.feedback_id
                ORDER BY f.created_at DESC
                """,
                conn,
            )
        if not df.empty:
            df["topics"] = df["topics"].apply(lambda value: json.loads(value) if isinstance(value, str) and value else [])
            df["next_steps"] = df["next_steps"].apply(lambda value: json.loads(value) if isinstance(value, str) and value else [])
        return df

    def clear(self) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM analysis")
            conn.execute("DELETE FROM feedback")
