from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from agents.common import invoke_structured_llm


class ExecutiveSummary(BaseModel):
    summary: str
    top_complaints: list[str] = Field(default_factory=list)
    positive_trends: list[str] = Field(default_factory=list)
    critical_issues: list[str] = Field(default_factory=list)
    business_insights: list[str] = Field(default_factory=list)


class ExecutiveSummaryAgent:
    def summarize(self, analyzed_records: list[dict[str, Any]]) -> ExecutiveSummary:
        fallback = self._fallback(analyzed_records)
        return invoke_structured_llm(
            system_prompt=(
                "Create an executive management summary from analyzed customer feedback. "
                "Highlight complaints, positive trends, critical issues, and business insights."
            ),
            user_prompt=f"Analyzed records: {analyzed_records[:50]}",
            schema=ExecutiveSummary,
            fallback=fallback,
        )

    def _fallback(self, records: list[dict[str, Any]]) -> ExecutiveSummary:
        if not records:
            return ExecutiveSummary(
                summary="No feedback records were available for analysis.",
                business_insights=["Upload feedback data to generate insights."],
            )

        sentiments = Counter(record.get("sentiment") for record in records)
        topics = Counter(topic for record in records for topic in record.get("topics", []))
        categories = Counter(record.get("category") for record in records)
        critical = [record for record in records if record.get("priority") in {"Critical", "High"}]
        positive_topics = Counter(
            topic
            for record in records
            if record.get("sentiment") == "Positive"
            for topic in record.get("topics", [])
        )

        return ExecutiveSummary(
            summary=(
                f"Analyzed {len(records)} feedback records. Sentiment mix is "
                f"{dict(sentiments)}. The most frequent topics are {topics.most_common(3)}."
            ),
            top_complaints=[f"{topic}: {count} mentions" for topic, count in topics.most_common(5)],
            positive_trends=[f"{topic}: {count} positive mentions" for topic, count in positive_topics.most_common(3)] or ["No dominant positive trend detected."],
            critical_issues=[
                f"{record.get('feedback_id')}: {record.get('category')} - {record.get('recommendation')}"
                for record in critical[:5]
            ] or ["No critical or high-priority issues detected."],
            business_insights=[
                f"Highest-volume function: {categories.most_common(1)[0][0]}.",
                "Focus weekly operating reviews on the highest-frequency topics and high-priority outliers.",
            ],
        )
