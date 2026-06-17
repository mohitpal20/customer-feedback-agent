from __future__ import annotations

from pydantic import BaseModel, Field

from agents.common import invoke_structured_llm, keywords_present


BUSINESS_FUNCTIONS = ["Operations", "Customer Experience", "Retail", "Security", "Facilities", "Billing", "Technology"]


class CategoryResult(BaseModel):
    category: str = Field(pattern="^(Operations|Customer Experience|Retail|Security|Facilities|Billing|Technology)$")
    reasoning: str


class IssueCategorizationAgent:
    def categorize(self, text: str, topics: list[str]) -> CategoryResult:
        fallback = self._heuristic(text, topics)
        return invoke_structured_llm(
            system_prompt=(
                "Categorize feedback into exactly one business function: "
                f"{', '.join(BUSINESS_FUNCTIONS)}. Return a concise reason."
            ),
            user_prompt=f"Feedback: {text}\nTopics: {topics}",
            schema=CategoryResult,
            fallback=fallback,
        )

    def _heuristic(self, text: str, topics: list[str]) -> CategoryResult:
        joined = f"{text} {' '.join(topics)}"
        if keywords_present(joined, ["security"]):
            category = "Security"
        elif keywords_present(joined, ["charged", "payment", "billing", "pay"]):
            category = "Billing"
        elif keywords_present(joined, ["app", "wifi", "wi-fi", "email", "technology"]):
            category = "Technology"
        elif keywords_present(joined, ["retail", "shopping", "food court", "price"]):
            category = "Retail"
        elif keywords_present(joined, ["restroom", "facilities", "lounge", "area", "gate"]):
            category = "Facilities"
        elif keywords_present(joined, ["queue", "boarding", "luggage", "baggage", "check-in"]):
            category = "Operations"
        else:
            category = "Customer Experience"
        return CategoryResult(category=category, reasoning="Category was selected from topic and keyword signals.")
