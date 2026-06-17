from __future__ import annotations

from pydantic import BaseModel, Field

from agents.common import keywords_present, invoke_structured_llm


ALLOWED_TOPICS = [
    "Staff Behavior",
    "Product Quality",
    "Waiting Time",
    "Pricing",
    "Customer Service",
    "Airport Facilities",
    "Technology",
    "Billing",
    "Security",
    "Retail",
]


class TopicResult(BaseModel):
    topics: list[str] = Field(default_factory=list)
    reasoning: str


class TopicExtractionAgent:
    def extract(self, text: str) -> TopicResult:
        fallback = self._heuristic(text)
        return invoke_structured_llm(
            system_prompt=(
                "Extract one or more business topics from customer feedback. "
                f"Prefer these labels when possible: {', '.join(ALLOWED_TOPICS)}."
            ),
            user_prompt=f"Feedback: {text}",
            schema=TopicResult,
            fallback=fallback,
        )

    def _heuristic(self, text: str) -> TopicResult:
        topics: list[str] = []
        rules = {
            "Staff Behavior": ["staff", "cashier", "agent", "member", "unprepared"],
            "Product Quality": ["quality", "luggage", "baggage", "food"],
            "Waiting Time": ["queue", "waiting", "slow", "delayed", "took too long"],
            "Pricing": ["price", "pricing", "expensive", "higher"],
            "Customer Service": ["support", "service", "respond", "helped", "friendly"],
            "Airport Facilities": ["restroom", "lounge", "area", "facilities", "signs", "wi-fi", "wifi"],
            "Technology": ["app", "email", "wi-fi", "wifi", "confirmation", "crashed"],
            "Billing": ["charged", "payment", "pay", "billing"],
            "Security": ["security"],
            "Retail": ["shopping", "retail", "food court"],
        }
        for topic, keywords in rules.items():
            if keywords_present(text, keywords):
                topics.append(topic)
        if not topics:
            topics.append("Customer Service")
        return TopicResult(topics=topics, reasoning="Topics were inferred from domain keywords.")
