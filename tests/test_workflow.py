from agents.ingestion_agent import FeedbackIngestionAgent
from database.sqlite_manager import SQLiteManager
from graph.workflow import CustomerFeedbackWorkflow


def test_workflow_runs_end_to_end(tmp_path):
    db = SQLiteManager(tmp_path / "feedback.db")
    ingestion = FeedbackIngestionAgent(db)
    result = ingestion.ingest_manual_text("The restroom was dirty and staff support was slow.")
    state = CustomerFeedbackWorkflow(db).run(result.records)
    assert len(state["analyzed_records"]) == 1
    record = state["analyzed_records"][0]
    assert record["sentiment"] in {"Positive", "Neutral", "Negative"}
    assert record["topics"]
    assert state["executive_summary"]["summary"]
