from __future__ import annotations

from pydantic import BaseModel, Field

from agents.common import invoke_structured_llm


class RecommendationResult(BaseModel):
    recommendation: str
    owner: str
    next_steps: list[str] = Field(default_factory=list)


class RecommendationAgent:
    def recommend(self, text: str, sentiment: str, category: str, topics: list[str], priority: str) -> RecommendationResult:
        fallback = self._fallback(category, topics, priority)
        return invoke_structured_llm(
            system_prompt=(
                "Generate a specific, actionable business recommendation for the feedback. "
                "Avoid generic advice. Include a likely owner and concrete next steps."
            ),
            user_prompt=(
                f"Feedback: {text}\nSentiment: {sentiment}\nCategory: {category}\n"
                f"Topics: {topics}\nPriority: {priority}"
            ),
            schema=RecommendationResult,
            fallback=fallback,
        )

    def _fallback(self, category: str, topics: list[str], priority: str) -> RecommendationResult:
        topic_text = ", ".join(topics)
        return RecommendationResult(
            recommendation=(
                f"Assign the {category} team to review the {topic_text} feedback, identify the failing step, "
                f"and implement a targeted fix based on the reported customer journey."
            ),
            owner=f"{category} Lead",
            next_steps=[
                "Validate the incident with frontline records or support logs.",
                "Define a corrective action with an accountable owner and due date.",
                f"Track recurrence weekly until {priority.lower()} priority risk is reduced.",
            ],
        )
