from agents.category_agent import IssueCategorizationAgent
from agents.priority_agent import PriorityScoringAgent
from agents.sentiment_agent import SentimentAnalysisAgent
from agents.topic_agent import TopicExtractionAgent


def test_sentiment_heuristic_negative_without_api_key():
    result = SentimentAnalysisAgent()._heuristic("The app crashed and support was slow.")
    assert result.sentiment == "Negative"
    assert result.confidence > 0


def test_topic_extraction_allows_multiple_topics():
    result = TopicExtractionAgent()._heuristic("Security queue was slow and staff were unprepared.")
    assert "Security" in result.topics
    assert "Waiting Time" in result.topics


def test_category_and_priority():
    category = IssueCategorizationAgent()._heuristic("The app charged me twice.", ["Billing", "Technology"])
    priority = PriorityScoringAgent()._heuristic("The app charged me twice.", "Negative", category.category, ["Billing"])
    assert category.category == "Billing"
    assert priority.priority in {"High", "Critical"}
