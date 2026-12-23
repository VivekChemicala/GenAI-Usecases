"""Shared data models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["positive_feedback", "negative_feedback", "query"]
Sentiment = Literal["positive", "neutral", "negative"]
TicketStatus = Literal["Unresolved", "In Progress", "Resolved"]
StepStatus = Literal["ok", "degraded", "failed"]
Outcome = Literal[
    "thanked",
    "ticket_created",
    "ticket_creation_failed",
    "status_returned",
    "ticket_not_found",
    "ticket_number_needed",
    "unsupported_question",
    "lookup_failed",
]

LABELS: tuple[Label, ...] = ("positive_feedback", "negative_feedback", "query")
TICKET_STATUSES: tuple[TicketStatus, ...] = ("Unresolved", "In Progress", "Resolved")

LABEL_NAMES: dict[str, str] = {
    "positive_feedback": "Positive feedback",
    "negative_feedback": "Negative feedback",
    "query": "Query",
}
HANDLER_FOR_LABEL: dict[str, str] = {
    "positive_feedback": "positive_feedback_handler",
    "negative_feedback": "negative_feedback_handler",
    "query": "query_handler",
}
AGENT_NAMES: dict[str, str] = {
    "classifier": "Classifier",
    "positive_feedback_handler": "Positive Feedback Handler",
    "negative_feedback_handler": "Negative Feedback Handler",
    "query_handler": "Query Handler",
}


class Classification(BaseModel):
    """Classifier decision. Also the structured-output schema sent to the LLM."""

    label: Label = Field(description="The single best category for the message.")
    sentiment: Sentiment = Field(description="The customer's tone.")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the label, from 0 to 1.")
    reason: str = Field(description="One short sentence explaining the label.")


class PersonalLine(BaseModel):
    """One LLM-written sentence that is added to a fixed response format."""

    sentence: str = Field(description="One short sentence addressed to the customer.")


class StepTrace(BaseModel):
    """One logged action taken by an agent: a model call, a rule or a database operation."""

    agent: str
    action: str
    mode: Literal["llm", "rules", "template", "database"]
    status: StepStatus = "ok"
    prompt: str = ""
    output: str = ""
    model: str = ""
    tokens: int = 0
    latency_ms: float = 0.0
    error: str = ""


class HandlerResult(BaseModel):
    response: str
    outcome: Outcome
    ticket_numbers: list[str] = Field(default_factory=list)
    steps: list[StepTrace] = Field(default_factory=list)


class InteractionResult(BaseModel):
    """Everything the UI and the evaluator need to know about one message."""

    interaction_id: int | None = None
    message: str
    customer_name: str = ""
    classification: Classification
    path: list[str]
    response: str
    outcome: Outcome
    ticket_numbers: list[str] = Field(default_factory=list)
    steps: list[StepTrace] = Field(default_factory=list)
    status: StepStatus = "ok"
    latency_ms: float = 0.0

    @property
    def path_text(self) -> str:
        return " → ".join(AGENT_NAMES[node] for node in self.path)
