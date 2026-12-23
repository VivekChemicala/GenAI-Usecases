"""LangGraph workflow: the Classifier routes each message to one handler agent."""

from __future__ import annotations

import logging
import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from banking_support.agents import ClassifierAgent, FeedbackHandlerAgent, QueryHandlerAgent
from banking_support.database import SupportDatabase
from banking_support.llm import LLM
from banking_support.models import (
    HANDLER_FOR_LABEL,
    Classification,
    HandlerResult,
    InteractionResult,
    StepTrace,
)
from banking_support.text_utils import redact

logger = logging.getLogger(__name__)


class SupportState(TypedDict, total=False):
    message: str
    customer_name: str
    examples: list[tuple[str, str]]
    classification: Classification
    result: HandlerResult
    path: Annotated[list[str], operator.add]
    steps: Annotated[list[StepTrace], operator.add]


class SupportWorkflow:
    def __init__(self, db: SupportDatabase, llm: LLM | None = None) -> None:
        self.db = db
        self.llm = llm
        self.classifier = ClassifierAgent(llm)
        self.feedback_handler = FeedbackHandlerAgent(llm, db)
        self.query_handler = QueryHandlerAgent(db)
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        graph = StateGraph(SupportState)
        graph.add_node("classifier", self._classify)
        graph.add_node("positive_feedback_handler", self._handle_positive)
        graph.add_node("negative_feedback_handler", self._handle_negative)
        graph.add_node("query_handler", self._handle_query)
        graph.add_edge(START, "classifier")
        graph.add_conditional_edges("classifier", self._route, list(HANDLER_FOR_LABEL.values()))
        for node in HANDLER_FOR_LABEL.values():
            graph.add_edge(node, END)
        return graph.compile()

    def _classify(self, state: SupportState) -> SupportState:
        classification, steps = self.classifier.run(state["message"], state["examples"])
        return {"classification": classification, "path": ["classifier"], "steps": steps}

    @staticmethod
    def _route(state: SupportState) -> str:
        return HANDLER_FOR_LABEL[state["classification"].label]

    def _handle_positive(self, state: SupportState) -> SupportState:
        result = self.feedback_handler.handle_positive(state["message"], state["customer_name"])
        return {"result": result, "path": ["positive_feedback_handler"], "steps": result.steps}

    def _handle_negative(self, state: SupportState) -> SupportState:
        result = self.feedback_handler.handle_negative(state["message"], state["customer_name"])
        return {"result": result, "path": ["negative_feedback_handler"], "steps": result.steps}

    def _handle_query(self, state: SupportState) -> SupportState:
        result = self.query_handler.run(state["message"], state["classification"].sentiment)
        return {"result": result, "path": ["query_handler"], "steps": result.steps}

    def invoke(self, message: str, customer_name: str = "", source: str = "chat") -> InteractionResult:
        """Process one message, log it and return the full result."""
        message = redact(message.strip())
        if not message:
            raise ValueError("Message is empty.")
        customer_name = " ".join(redact(customer_name).split())

        start = time.perf_counter()
        state = self.graph.invoke({
            "message": message, "customer_name": customer_name, "examples": self._approved_examples(),
        })
        steps: list[StepTrace] = state["steps"]
        statuses = {step.status for step in steps}
        output = InteractionResult(
            message=message,
            customer_name=customer_name,
            classification=state["classification"],
            path=state["path"],
            response=state["result"].response,
            outcome=state["result"].outcome,
            ticket_numbers=state["result"].ticket_numbers,
            steps=steps,
            status="failed" if "failed" in statuses else "degraded" if "degraded" in statuses else "ok",
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
        try:
            output.interaction_id = self.db.log_interaction(output, source)
        except Exception:
            logger.exception("Could not log the interaction.")
        return output

    def _approved_examples(self) -> list[tuple[str, str]]:
        try:
            return self.db.approved_examples()
        except Exception:
            logger.exception("Could not load approved corrections.")
            return []
