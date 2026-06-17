from __future__ import annotations

from pydantic import BaseModel, Field

from agents.common import invoke_structured_llm, keywords_present


class PriorityResult(BaseModel):
    priority: str = Field(pattern="^(Critical|High|Medium|Low)$")
    score: int = Field(ge=1, le=100)
    reasoning: str


class PriorityScoringAgent:
    def score(self, text: str, sentiment: str, category: str, topics: list[str]) -> PriorityResult:
        fallback = self._heuristic(text, sentiment, category, topics)
        return invoke_structured_llm(
            system_prompt=(
                "Assign issue priority for business action. Consider sentiment severity, safety, billing, "
                "operational disruption, customer impact, and reputational risk."
            ),
            user_prompt=f"Feedback: {text}\nSentiment: {sentiment}\nCategory: {category}\nTopics: {topics}",
            schema=PriorityResult,
            fallback=fallback,
        )

    def _heuristic(self, text: str, sentiment: str, category: str, topics: list[str]) -> PriorityResult:
        score = 25
        if sentiment == "Negative":
            score += 35
        elif sentiment == "Neutral":
            score += 15
        if category in {"Security", "Billing", "Operations", "Technology"}:
            score += 15
        if keywords_present(text, ["crashed", "charged twice", "dirty", "delayed", "chaotic", "not working", "luggage"]):
            score += 15
        score = min(score, 100)
        if score >= 85:
            priority = "Critical"
        elif score >= 65:
            priority = "High"
        elif score >= 40:
            priority = "Medium"
        else:
            priority = "Low"
        return PriorityResult(priority=priority, score=score, reasoning="Priority combines sentiment, impact category, and severity keywords.")
