from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from pydantic import BaseModel, Field

from agents.common import FeedbackRecord, normalize_text
from database.sqlite_manager import SQLiteManager

logger = logging.getLogger(__name__)


class IngestionResult(BaseModel):
    records: list[FeedbackRecord] = Field(default_factory=list)
    inserted_count: int = 0
    errors: list[str] = Field(default_factory=list)


class FeedbackIngestionAgent:
    """Validates, cleans, and persists incoming feedback."""

    required_column = "feedback"

    def __init__(self, db: SQLiteManager | None = None) -> None:
        self.db = db

    def ingest_file(self, file_path: str | Path) -> IngestionResult:
        path = Path(file_path)
        if not path.exists():
            return IngestionResult(errors=[f"File not found: {path}"])

        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        elif path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        else:
            return IngestionResult(errors=["Only CSV and Excel files are supported."])

        return self.ingest_dataframe(df)

    def ingest_manual_text(self, text: str, metadata: dict[str, Any] | None = None) -> IngestionResult:
        metadata = metadata or {}
        df = pd.DataFrame([{**metadata, "feedback": text}])
        return self.ingest_dataframe(df)

    def ingest_dataframe(self, df: pd.DataFrame) -> IngestionResult:
        errors: list[str] = []
        if self.required_column not in df.columns:
            return IngestionResult(errors=["Input data must include a 'feedback' column."])

        records: list[FeedbackRecord] = []
        for index, row in df.fillna("").iterrows():
            raw_text = normalize_text(row.get("feedback", ""))
            if not raw_text:
                errors.append(f"Row {index + 1}: empty feedback skipped.")
                continue

            feedback_id = normalize_text(row.get("feedback_id", "")) or f"FB-{uuid4().hex[:10].upper()}"
            record = FeedbackRecord(
                feedback_id=feedback_id,
                feedback=raw_text,
                clean_text=raw_text.lower(),
                customer_name=normalize_text(row.get("customer_name", "")) or None,
                channel=normalize_text(row.get("channel", "")) or None,
                location=normalize_text(row.get("location", "")) or None,
                date=normalize_text(row.get("date", "")) or None,
            )
            records.append(record)

        inserted_count = 0
        if self.db and records:
            inserted_count = self.db.insert_feedback_records(records)
            logger.info("Inserted %s feedback records", inserted_count)

        return IngestionResult(records=records, inserted_count=inserted_count, errors=errors)
