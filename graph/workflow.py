from __future__ import annotations

import logging
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agents.category_agent import IssueCategorizationAgent
from agents.common import FeedbackRecord
from agents.priority_agent import PriorityScoringAgent
from agents.recommendation_agent import RecommendationAgent
from agents.sentiment_agent import SentimentAnalysisAgent
from agents.summary_agent import ExecutiveSummaryAgent
from agents.topic_agent import TopicExtractionAgent
from database.sqlite_manager import SQLiteManager

logger = logging.getLogger(__name__)


class WorkflowState(TypedDict, total=False):
    records: list[dict[str, Any]]
    current_index: int
    current_record: dict[str, Any]
    analyzed_records: list[dict[str, Any]]
    executive_summary: dict[str, Any]
    errors: list[str]


class CustomerFeedbackWorkflow:
    def __init__(self, db: SQLiteManager | None = None) -> None:
        self.db = db
        self.sentiment_agent = SentimentAnalysisAgent()
        self.topic_agent = TopicExtractionAgent()
        self.category_agent = IssueCategorizationAgent()
        self.priority_agent = PriorityScoringAgent()
        self.recommendation_agent = RecommendationAgent()
        self.summary_agent = ExecutiveSummaryAgent()
        self.graph = self._build_graph().compile()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(WorkflowState)
        graph.add_node("prepare_next", self._prepare_next)
        graph.add_node("sentiment", self._sentiment)
        graph.add_node("topics", self._topics)
        graph.add_node("category", self._category)
        graph.add_node("priority", self._priority)
        graph.add_node("recommendation", self._recommendation)
        graph.add_node("persist", self._persist)
        graph.add_node("summary", self._summary)

        graph.set_entry_point("prepare_next")
        graph.add_conditional_edges("prepare_next", self._has_current, {True: "sentiment", False: "summary"})
        graph.add_edge("sentiment", "topics")
        graph.add_edge("topics", "category")
        graph.add_edge("category", "priority")
        graph.add_edge("priority", "recommendation")
        graph.add_edge("recommendation", "persist")
        graph.add_edge("persist", "prepare_next")
        graph.add_edge("summary", END)
        return graph

    def run(self, records: list[FeedbackRecord | dict[str, Any]]) -> WorkflowState:
        normalized = [record.model_dump() if isinstance(record, FeedbackRecord) else record for record in records]
        initial: WorkflowState = {"records": normalized, "current_index": 0, "analyzed_records": [], "errors": []}
        return self.graph.invoke(initial)

    def _prepare_next(self, state: WorkflowState) -> WorkflowState:
        records = state.get("records", [])
        index = state.get("current_index", 0)
        if index >= len(records):
            state.pop("current_record", None)
            return state
        state["current_record"] = dict(records[index])
        state["current_index"] = index + 1
        return state

    def _has_current(self, state: WorkflowState) -> bool:
        return bool(state.get("current_record"))

    def _sentiment(self, state: WorkflowState) -> WorkflowState:
        record = state["current_record"]
        result = self.sentiment_agent.analyze(record["feedback"])
        record.update(
            sentiment=result.sentiment,
            confidence=result.confidence,
            sentiment_reasoning=result.reasoning,
        )
        return state

    def _topics(self, state: WorkflowState) -> WorkflowState:
        record = state["current_record"]
        result = self.topic_agent.extract(record["feedback"])
        record.update(topics=result.topics, topic_reasoning=result.reasoning)
        return state

    def _category(self, state: WorkflowState) -> WorkflowState:
        record = state["current_record"]
        result = self.category_agent.categorize(record["feedback"], record.get("topics", []))
        record.update(category=result.category, category_reasoning=result.reasoning)
        return state

    def _priority(self, state: WorkflowState) -> WorkflowState:
        record = state["current_record"]
        result = self.priority_agent.score(
            record["feedback"],
            record.get("sentiment", "Neutral"),
            record.get("category", "Customer Experience"),
            record.get("topics", []),
        )
        record.update(priority=result.priority, priority_score=result.score, priority_reasoning=result.reasoning)
        return state

    def _recommendation(self, state: WorkflowState) -> WorkflowState:
        record = state["current_record"]
        result = self.recommendation_agent.recommend(
            record["feedback"],
            record.get("sentiment", "Neutral"),
            record.get("category", "Customer Experience"),
            record.get("topics", []),
            record.get("priority", "Medium"),
        )
        record.update(
            recommendation=result.recommendation,
            owner=result.owner,
            next_steps=result.next_steps,
        )
        return state

    def _persist(self, state: WorkflowState) -> WorkflowState:
        record = dict(state["current_record"])
        state.setdefault("analyzed_records", []).append(record)
        if self.db:
            try:
                self.db.upsert_analysis(record)
            except Exception as exc:
                logger.exception("Failed to persist analysis for %s", record.get("feedback_id"))
                state.setdefault("errors", []).append(str(exc))
        return state

    def _summary(self, state: WorkflowState) -> WorkflowState:
        summary = self.summary_agent.summarize(state.get("analyzed_records", []))
        state["executive_summary"] = summary.model_dump()
        return state
