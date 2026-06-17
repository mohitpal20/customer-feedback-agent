from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from agents.ingestion_agent import FeedbackIngestionAgent
from database.sqlite_manager import SQLiteManager
from graph.workflow import CustomerFeedbackWorkflow


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def analyze_file(input_path: str, output_path: str | None = None) -> pd.DataFrame:
    db = SQLiteManager()
    ingestion = FeedbackIngestionAgent(db)
    ingestion_result = ingestion.ingest_file(input_path)
    if ingestion_result.errors:
        for error in ingestion_result.errors:
            logging.warning(error)
    if not ingestion_result.records:
        raise ValueError("No valid feedback records found.")

    workflow = CustomerFeedbackWorkflow(db)
    workflow.run(ingestion_result.records)
    df = db.fetch_analysis()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        export_df = df.copy()
        export_df["topics"] = export_df["topics"].apply(lambda items: ", ".join(items))
        export_df["next_steps"] = export_df["next_steps"].apply(lambda items: " | ".join(items))
        export_df.to_csv(output_path, index=False)
    return df


def main() -> None:
    load_dotenv()
    configure_logging()
    parser = argparse.ArgumentParser(description="Customer Feedback Intelligence Agent")
    parser.add_argument("--input", default="data/sample_feedback.csv", help="CSV or Excel file to analyze.")
    parser.add_argument("--output", default="reports/analysis_results.csv", help="CSV output path.")
    args = parser.parse_args()
    df = analyze_file(args.input, args.output)
    print(f"Analyzed {len(df)} records. Results saved to {args.output}")


if __name__ == "__main__":
    main()
