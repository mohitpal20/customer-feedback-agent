from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Iterable

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

load_dotenv()

logger = logging.getLogger(__name__)


class AgentRuntimeConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    temperature: float = 0.1
    timeout: int = 30


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    return cleaned


def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def get_llm(config: AgentRuntimeConfig | None = None) -> Any | None:
    if not has_openai_key():
        return None
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        logger.warning("langchain-openai is not installed; using fallback logic.")
        return None
    config = config or AgentRuntimeConfig()
    return ChatOpenAI(
        model=config.model_name,
        temperature=config.temperature,
        timeout=config.timeout,
    )


def parse_json_object(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def invoke_structured_llm(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: type[BaseModel],
    fallback: BaseModel,
    config: AgentRuntimeConfig | None = None,
) -> BaseModel:
    llm = get_llm(config)
    if llm is None:
        return fallback

    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        structured = llm.with_structured_output(schema)
        result = structured.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)
    except Exception as exc:
        logger.warning("Structured LLM call failed, using fallback: %s", exc)
        return fallback


def keywords_present(text: str, keywords: Iterable[str]) -> bool:
    lower = text.lower()
    return any(keyword in lower for keyword in keywords)


class FeedbackRecord(BaseModel):
    feedback_id: str
    feedback: str
    clean_text: str
    customer_name: str | None = None
    channel: str | None = None
    location: str | None = None
    date: str | None = None
