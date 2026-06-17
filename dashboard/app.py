from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.ingestion_agent import FeedbackIngestionAgent
from database.sqlite_manager import SQLiteManager
from graph.workflow import CustomerFeedbackWorkflow
from reports.report_generator import build_management_report

load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(page_title="Customer Feedback Intelligence Agent", layout="wide")


@st.cache_resource
def get_db() -> SQLiteManager:
    db_path = os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "data" / "feedback.db"))
    return SQLiteManager(db_path)


def run_analysis_from_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    db = get_db()
    ingestion = FeedbackIngestionAgent(db)
    result = ingestion.ingest_dataframe(df)
    if result.errors:
        for error in result.errors:
            st.warning(error)
    if not result.records:
        st.error("No valid feedback records found.")
        return {}
    workflow = CustomerFeedbackWorkflow(db)
    with st.spinner("Coordinating analysis agents..."):
        return workflow.run(result.records)


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file type.")


def flatten_for_export(df: pd.DataFrame) -> pd.DataFrame:
    export = df.copy()
    for column in ["topics", "next_steps"]:
        if column in export.columns:
            export[column] = export[column].apply(lambda items: ", ".join(items) if isinstance(items, list) else items)
    return export


def render_charts(df: pd.DataFrame) -> None:
    col1, col2, col3 = st.columns(3)
    with col1:
        sentiment_counts = df["sentiment"].fillna("Unassigned").value_counts().reset_index()
        sentiment_counts.columns = ["Sentiment", "Count"]
        st.plotly_chart(px.pie(sentiment_counts, values="Count", names="Sentiment", title="Sentiment Distribution"), use_container_width=True)
    with col2:
        priority_counts = df["priority"].fillna("Unassigned").value_counts().reset_index()
        priority_counts.columns = ["Priority", "Count"]
        st.plotly_chart(px.bar(priority_counts, x="Priority", y="Count", title="Priority Distribution"), use_container_width=True)
    with col3:
        topic_counts = df.explode("topics")["topics"].fillna("Unassigned").value_counts().head(10).reset_index()
        topic_counts.columns = ["Topic", "Count"]
        st.plotly_chart(px.bar(topic_counts, x="Count", y="Topic", orientation="h", title="Topic Frequency"), use_container_width=True)


def render_filters(df: pd.DataFrame) -> pd.DataFrame:
    with st.sidebar:
        st.header("Filters")
        sentiment = st.multiselect("Sentiment", sorted(df["sentiment"].dropna().unique().tolist()))
        priority = st.multiselect("Priority", sorted(df["priority"].dropna().unique().tolist()))
        category = st.multiselect("Category", sorted(df["category"].dropna().unique().tolist()))
    filtered = df.copy()
    if sentiment:
        filtered = filtered[filtered["sentiment"].isin(sentiment)]
    if priority:
        filtered = filtered[filtered["priority"].isin(priority)]
    if category:
        filtered = filtered[filtered["category"].isin(category)]
    return filtered


def main() -> None:
    st.title("Customer Feedback Intelligence Agent")
    db = get_db()
    page = st.sidebar.radio("Navigation", ["File Upload", "Feedback Analysis", "Executive Summary"])

    if page == "File Upload":
        st.subheader("Upload Feedback")
        uploaded_file = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"])
        manual_text = st.text_area("Manual feedback input", height=140)
        col1, col2 = st.columns([1, 1])
        with col1:
            if uploaded_file and st.button("Analyze Uploaded File", type="primary"):
                df = read_uploaded_file(uploaded_file)
                state = run_analysis_from_dataframe(df)
                st.session_state["executive_summary"] = state.get("executive_summary", {})
                st.success(f"Analyzed {len(state.get('analyzed_records', []))} records.")
        with col2:
            if manual_text and st.button("Analyze Manual Feedback"):
                state = run_analysis_from_dataframe(pd.DataFrame([{"feedback": manual_text, "channel": "Manual"}]))
                st.session_state["executive_summary"] = state.get("executive_summary", {})
                st.success("Manual feedback analyzed.")
        st.caption("Required column for files: feedback. Optional columns: feedback_id, customer_name, channel, location, date.")

    analysis_df = db.fetch_analysis()

    if page == "Feedback Analysis":
        st.subheader("Feedback Analysis")
        if analysis_df.empty:
            st.info("Upload feedback to begin analysis.")
            return
        filtered = render_filters(analysis_df)
        render_charts(filtered)
        st.dataframe(
            flatten_for_export(filtered),
            use_container_width=True,
            column_config={"feedback": st.column_config.TextColumn(width="large")},
        )
        csv_bytes = flatten_for_export(filtered).to_csv(index=False).encode("utf-8")
        st.download_button("Download Results CSV", csv_bytes, "feedback_analysis_results.csv", "text/csv")

    if page == "Executive Summary":
        st.subheader("Executive Summary")
        if analysis_df.empty:
            st.info("Analyze feedback to generate an executive summary.")
            return
        summary = st.session_state.get("executive_summary")
        if not summary:
            workflow = CustomerFeedbackWorkflow()
            summary = workflow.summary_agent.summarize(analysis_df.to_dict("records")).model_dump()
            st.session_state["executive_summary"] = summary
        st.write(summary.get("summary", ""))
        for title, key in [
            ("Top Complaints", "top_complaints"),
            ("Positive Trends", "positive_trends"),
            ("Critical Issues", "critical_issues"),
            ("Business Insights", "business_insights"),
        ]:
            st.markdown(f"### {title}")
            for item in summary.get(key, []):
                st.write(f"- {item}")
        pdf = build_management_report(analysis_df, summary)
        st.download_button("Download Management Report PDF", pdf, "management_report.pdf", "application/pdf")


if __name__ == "__main__":
    main()
