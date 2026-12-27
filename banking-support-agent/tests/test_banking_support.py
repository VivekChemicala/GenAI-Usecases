"""Tests run offline: LLM calls are replaced with a fake."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from banking_support import database as database_module
from banking_support.agents import CLASSIFIER_PROMPT, EMPATHY_FALLBACK
from banking_support.config import get_settings
from banking_support.database import SupportDatabase
from banking_support.evaluation import load_cases, run_evaluation
from banking_support.graph import SupportWorkflow
from banking_support.models import Classification, PersonalLine
from banking_support.scenarios import SCENARIOS, UnavailableLLM, UnavailableTickets, run_scenario
from banking_support.text_utils import extract_ticket_numbers, redact

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


class FakeLLM:
    model = "fake"

    def __init__(self, label: str = "negative_feedback", sentence: str = "We know a missing card is stressful."):
        self.label = label
        self.sentence = sentence
        self.systems: list[str] = []

    def structured(self, schema, system, user):
        self.systems.append(system)
        if schema is Classification:
            return Classification(label=self.label, sentiment="neutral", confidence=0.9, reason="fake"), 10
        return PersonalLine(sentence=self.sentence), 5


@pytest.fixture
def db(tmp_path):
    return SupportDatabase(tmp_path / "support.db")


def test_positive_feedback_uses_required_format(db):
    result = SupportWorkflow(db, FakeLLM("positive_feedback", "Glad your login works again.")).invoke(
        "Thanks for sorting out my net banking login issue.", "Asha"
    )
    assert result.path == ["classifier", "positive_feedback_handler"]
    assert result.response == (
        "Thank you for your kind words, Asha! We're delighted to assist you. Glad your login works again."
    )


def test_negative_feedback_creates_unresolved_ticket(db):
    before = len(db.list_tickets())
    result = SupportWorkflow(db, FakeLLM()).invoke("My debit card replacement still hasn't arrived.", "Asha")
    [number] = result.ticket_numbers
    ticket = db.get_ticket(number)
    assert len(number) == 6 and len(db.list_tickets()) == before + 1
    assert (ticket["status"], ticket["customer_name"]) == ("Unresolved", "Asha")
    assert (
        f"We apologize for the inconvenience. A new ticket #{number} has been generated, "
        "and our team will follow up shortly."
    ) in result.response


def test_query_returns_current_status(db):
    workflow = SupportWorkflow(db, FakeLLM("query"))
    message = "Could you check the status of ticket 538214?"
    assert workflow.invoke(message).response == "Your ticket #538214 is currently marked as: Unresolved."
    db.update_ticket_status("538214", "Resolved")
    assert workflow.invoke(message).response == "Your ticket #538214 is currently marked as: Resolved."


@pytest.mark.parametrize("message, outcome", [
    ("What is the status of ticket 111222?", "ticket_not_found"),
    ("Can you check my ticket?", "ticket_number_needed"),
    ("Any progress on my case?", "ticket_number_needed"),
    ("How is case 6509 coming along?", "ticket_number_needed"),
    ("What are your opening hours?", "unsupported_question"),
    ("What documents do I need to request a debit card?", "unsupported_question"),
    ("Can I request 2 debit cards?", "unsupported_question"),
    ("Who do I call in case I lose my card?", "unsupported_question"),
])
def test_query_without_a_known_ticket(db, message, outcome):
    assert SupportWorkflow(db, FakeLLM("query")).invoke(message).outcome == outcome


@pytest.mark.parametrize("sentence", ["You will get a refund.", "Fixed in 24 hours.", "", "x" * 300])
def test_unsafe_llm_sentences_are_replaced(db, sentence):
    result = SupportWorkflow(db, FakeLLM(sentence=sentence)).invoke("My card is missing.")
    assert result.response.startswith(EMPATHY_FALLBACK)
    assert result.status == "degraded"


def test_llm_outage_falls_back_to_rules(db):
    result = SupportWorkflow(db, UnavailableLLM()).invoke("My card still hasn't arrived.")
    assert (result.outcome, result.status) == ("ticket_created", "degraded")


@pytest.mark.parametrize("message", [
    "Is ticket 412076 resolved yet? This is so frustrating.",
    "I'm annoyed. When will ticket 412076 be fixed?",
    "This is so frustrating. Have you resolved ticket 412076?",
    "This is so frustrating. Has 412076 been resolved?",
    "I'm annoyed. When will 412076 be fixed?",
])
def test_rules_treat_resolution_questions_as_status_requests(db, message):
    before = len(db.list_tickets())
    result = SupportWorkflow(db).invoke(message)
    assert (result.outcome, result.ticket_numbers) == ("status_returned", ["412076"])
    assert len(db.list_tickets()) == before


@pytest.mark.parametrize("message", [
    "Why was I charged twice for a completed transfer of 250000?",
    "Why was 250000 charged twice from a closed account?",
])
def test_rules_keep_complaints_that_mention_an_amount(db, message):
    assert SupportWorkflow(db).invoke(message).outcome == "ticket_created"


def test_labelled_password_problem_opens_a_ticket(db):
    assert SupportWorkflow(db).invoke("Password: not working").outcome == "ticket_created"


def test_ticket_outage_does_not_claim_a_ticket_exists(db):
    result = SupportWorkflow(UnavailableTickets(db.path), None).invoke("My transfer failed.")
    assert (result.outcome, result.status, result.ticket_numbers) == ("ticket_creation_failed", "failed", [])
    assert "has not been recorded" in result.response


def test_ticket_number_collision_is_retried(db, monkeypatch):
    draws = iter([650932 - 100_000, 784521 - 100_000])
    monkeypatch.setattr(database_module.secrets, "randbelow", lambda _: next(draws))
    assert db.create_ticket("Asha", "Issue") == "784521"
    assert db.get_ticket("650932")["status"] == "Resolved"


def test_database_rejects_invalid_values(db):
    with pytest.raises(ValueError):
        db.update_ticket_status("650932", "Closed")
    with pytest.raises(sqlite3.IntegrityError), db._connect() as conn:
        conn.execute("INSERT INTO support_tickets VALUES ('12345', 'A', 'B', 'Resolved', '', '')")


@pytest.mark.parametrize("text, expected", [
    ("Could you check the status of ticket 650932?", ["650932"]),
    ("Ticket number is #650932", ["650932"]),
    ("650 932", ["650932"]),
    ("tickets 650932 and 412076, and 650932 again", ["650932", "412076"]),
    ("Check tickets 650932,412076", ["650932", "412076"]),
    ("tickets #650932, #412076, and 905467", ["650932", "412076", "905467"]),
    ("Are tickets 650932 and 412076 done? My branch code is 123456.", ["650932", "412076"]),
    ("check tickets 650932 and also 412076", ["650932", "412076"]),
    ("650932,412076", ["650932", "412076"]),
    ("Check 650932 and 412076 tickets", ["650932", "412076"]),
    ("I sent 250,000 or 1,250000", []),
    ("Sent $250000 and opened ticket 905467", ["905467"]),
    ("I sent 250000 rupees", []),
    ("ticket 6509", []),
    ("ticket 65093211", []),
])
def test_extract_ticket_numbers(text, expected):
    assert extract_ticket_numbers(text) == expected


@pytest.mark.parametrize("secret", ["4111 1111 1111 1111", "4111111111111111", "123-45-6789", "0012345678"])
def test_sensitive_numbers_never_reach_llm_or_logs(db, secret):
    llm = FakeLLM()
    SupportWorkflow(db, llm).invoke(f"My card {secret} was declined, my PIN is 4821.")
    stored = json.dumps([db.list_interactions(), db.list_tickets(), db.get_steps(1)])
    assert secret not in stored and "4821" not in stored
    assert "650932" in redact("ticket 650932")


@pytest.mark.parametrize("text, secret", [
    ("My password is Hunter2!", "Hunter2"),
    ("password: correcthorse", "correcthorse"),
    ("password: lovely", "lovely"),
    ("password: never and I still cannot log in", "never"),
    ("My password is: charming", "charming"),
    ("I changed my password to Blue42sky and it fails", "Blue42sky"),
    ("My password was swordfish.", "swordfish"),
])
def test_text_passwords_are_redacted(text, secret):
    assert secret not in redact(text) and "[REDACTED]" in redact(text)


@pytest.mark.parametrize("text", [
    "My password is not working", "The password is wrong.", "I need a password reset", "password was reset twice",
    "My password is failing", "My password is constantly rejected",
])
def test_password_problems_are_not_redacted(text):
    assert redact(text) == text


def test_interactions_steps_and_stats_are_logged(db):
    result = SupportWorkflow(db, FakeLLM()).invoke("My card is missing.", "Asha")
    [row] = db.list_interactions()
    assert (row["id"], row["ticket_numbers"]) == (result.interaction_id, result.ticket_numbers[0])
    steps = db.get_steps(row["id"])
    assert [s["action"] for s in steps] == ["Classify message", "Create ticket", "Write empathy line"]
    assert CLASSIFIER_PROMPT in steps[0]["prompt"]
    stats = {s["agent"]: s for s in db.agent_stats()}
    assert stats["negative_feedback_handler"]["runs"] == 1
    assert stats["classifier"]["success_rate"] == 1


def test_only_approved_corrections_reach_the_classifier(db):
    llm = FakeLLM("query")
    workflow = SupportWorkflow(db, llm)
    first = workflow.invoke("My cheque bounced")
    db.save_feedback(first.interaction_id, helpful=False, corrected_label="negative_feedback")
    workflow.invoke("Hello")
    assert "My cheque bounced" not in llm.systems[-1]
    db.set_correction_approved(first.interaction_id, "negative_feedback", True)
    workflow.invoke("Hello")
    assert '"My cheque bounced" -> negative_feedback' in llm.systems[-1]


def test_changed_correction_is_not_approved_unseen(db):
    interaction_id = SupportWorkflow(db).invoke("My cheque bounced").interaction_id
    db.save_feedback(interaction_id, helpful=False, corrected_label="negative_feedback")
    db.save_feedback(interaction_id, helpful=False, corrected_label="positive_feedback")
    db.set_correction_approved(interaction_id, "negative_feedback", True)
    assert not db.approved_examples()


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_scenarios(db, scenario):
    # The keyword rules do not recognize a problem phrased as a question.
    llm = FakeLLM() if scenario.name == "Problem phrased as a question" else None
    _, passed = run_scenario(scenario, db, llm, "Asha")
    assert passed


def test_evaluation_cases_do_not_overlap_classifier_examples():
    cases = load_cases()
    assert len({c["message"] for c in cases}) == len(cases) == 60
    assert not [c["message"] for c in cases if f'"{c["message"]}"' in CLASSIFIER_PROMPT]


def test_evaluation_summary_counts_errors():
    cases = [c for c in load_cases() if c["expected_label"] != "query"][:25]
    summary = run_evaluation(FakeLLM("negative_feedback"), cases=cases)["summary"]
    assert summary["classification_accuracy"] == pytest.approx(5 / 25)
    assert summary["routing_success_rate"] == pytest.approx(5 / 25)
    assert summary["per_class"]["negative_feedback"]["recall"] == 1


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORT_DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    yield AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    get_settings.cache_clear()


def _click(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def test_app_handles_a_message_and_scenarios(app):
    assert not app.exception
    app = _click(app, "Check a ticket")
    assert not app.exception
    assert any("650932 is currently marked as" in m.value.replace("\\", "") for m in app.markdown)
    app = _click(app, "Run")
    assert not app.exception
    assert any("scenarios behaved as expected" in m.value for m in app.markdown)


@pytest.mark.parametrize("message", ["1. Thanks for helping", "2) Thanks", "- Thanks", "+ Thanks"])
def test_app_shows_list_markers_as_text(app, message):
    app.chat_input[0].set_value(message).run()
    marker = message.split()[0]
    escaped = f"{marker[:-1]}\\{marker[-1]}"
    assert any(m.value.startswith(f"{escaped} Thanks") for m in app.markdown)


def test_app_keeps_approvals_made_in_another_session(app, tmp_path):
    db = SupportDatabase(tmp_path / "app.db")
    interaction_id = SupportWorkflow(db).invoke("My cheque bounced").interaction_id
    db.save_feedback(interaction_id, helpful=False, corrected_label="negative_feedback")

    app.run()
    db.set_correction_approved(interaction_id, "negative_feedback", True)
    app.run()
    assert db.approved_examples() and app.checkbox[0].value

    app.checkbox[0].uncheck().run()
    assert not db.approved_examples() and not app.checkbox[0].value
    app.checkbox[0].check().run()
    assert db.approved_examples() and app.checkbox[0].value
    assert not app.exception
