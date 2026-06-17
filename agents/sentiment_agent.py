from __future__ import annotations

from pydantic import BaseModel, Field

from agents.common import keywords_present, invoke_structured_llm


class SentimentResult(BaseModel):
    sentiment: str = Field(pattern="^(Positive|Neutral|Negative)$")
    confidence: float = Field(ge=0, le=1)
    reasoning: str


class SentimentAnalysisAgent:
    def analyze(self, text: str) -> SentimentResult:
        fallback = self._heuristic(text)
        return invoke_structured_llm(
            system_prompt=(
                "You classify customer feedback sentiment. Return only the requested structured fields. "
                "Use Positive, Neutral, or Negative."
            ),
            user_prompt=f"Feedback: {text}",
            schema=SentimentResult,
            fallback=fallback,
        )

    def _heuristic(self, text: str) -> SentimentResult:
        negative = ["bad", "slow", "dirty", "delayed", "crashed", "chaotic", "charged", "stressful", "not working"]
        positive = ["great", "excellent", "loved", "friendly", "clean", "quick", "comfortable", "reliable", "polite"]
        has_negative = keywords_present(text, negative)
        has_positive = keywords_present(text, positive)
        if has_negative and not has_positive:
            return SentimentResult(sentiment="Negative", confidence=0.78, reasoning="Negative service or reliability terms were detected.")
        if has_positive and not has_negative:
            return SentimentResult(sentiment="Positive", confidence=0.78, reasoning="Positive experience terms were detected.")
        if has_positive and has_negative:
            return SentimentResult(sentiment="Neutral", confidence=0.64, reasoning="The feedback contains both positive and negative signals.")
        return SentimentResult(sentiment="Neutral", confidence=0.55, reasoning="No strong positive or negative signal was detected.")
