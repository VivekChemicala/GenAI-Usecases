"""Ready-made test scenarios for each agent, including simulated outages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from banking_support.database import SupportDatabase
from banking_support.graph import SupportWorkflow
from banking_support.llm import LLM
from banking_support.models import HANDLER_FOR_LABEL, InteractionResult, Label, Outcome, StepStatus


@dataclass(frozen=True)
class Scenario:
    name: str
    message: str
    label: Label
    outcome: Outcome
    outage: Literal["", "llm", "tickets"] = ""
    status: StepStatus = "ok"


SCENARIOS = [
    Scenario("Positive feedback", "Thanks for sorting out my net banking login issue.",
             "positive_feedback", "thanked"),
    Scenario("Negative feedback", "My debit card replacement still hasn't arrived.",
             "negative_feedback", "ticket_created"),
    Scenario("Ticket status query", "Could you check the status of ticket 650932?",
             "query", "status_returned"),
    Scenario("Problem phrased as a question", "Why was I charged twice for the same purchase?",
             "negative_feedback", "ticket_created"),
    Scenario("Several tickets", "Please check tickets 650932 and 412076.", "query", "status_returned"),
    Scenario("Unknown ticket", "What is the status of ticket 111222?", "query", "ticket_not_found"),
    Scenario("Missing ticket number", "Can you check the status of my ticket?", "query", "ticket_number_needed"),
    Scenario("LLM outage", "My debit card replacement still hasn't arrived.",
             "negative_feedback", "ticket_created", outage="llm", status="degraded"),
    Scenario("Ticket database outage", "My transfer failed but the money left my account.",
             "negative_feedback", "ticket_creation_failed", outage="tickets", status="failed"),
]


class UnavailableLLM:
    model = "simulated outage"

    def structured(self, schema: Any, system: str, user: str) -> Any:
        raise ConnectionError("Simulated LLM outage")


class UnavailableTickets(SupportDatabase):
    """Ticket reads and writes fail, while logging keeps working."""

    def create_ticket(self, *args: Any, **kwargs: Any) -> str:
        raise ConnectionError("Simulated ticket database outage")

    def get_ticket(self, ticket_number: str) -> dict[str, Any] | None:
        raise ConnectionError("Simulated ticket database outage")


def run_scenario(
    scenario: Scenario, db: SupportDatabase, llm: LLM | None, customer_name: str
) -> tuple[InteractionResult, bool]:
    """Run one scenario and return the result and whether it behaved as expected."""
    if scenario.outage == "llm":
        llm = UnavailableLLM()
    elif scenario.outage == "tickets":
        db = UnavailableTickets(db.path)
    result = SupportWorkflow(db, llm).invoke(scenario.message, customer_name, source="scenario")
    passed = (
        result.path[-1] == HANDLER_FOR_LABEL[scenario.label]
        and result.outcome == scenario.outcome
        and result.status == scenario.status
    )
    return result, passed
