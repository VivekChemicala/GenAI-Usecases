"""SQLite storage for support tickets, interaction logs, agent traces and user feedback."""

from __future__ import annotations

import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from banking_support.models import TICKET_STATUSES, InteractionResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_number TEXT PRIMARY KEY CHECK (ticket_number GLOB '[1-9][0-9][0-9][0-9][0-9][0-9]'),
    customer_name TEXT NOT NULL,
    issue         TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('Unresolved', 'In Progress', 'Resolved')),
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS interactions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT NOT NULL,
    source         TEXT NOT NULL,
    customer_name  TEXT NOT NULL,
    message        TEXT NOT NULL,
    label          TEXT NOT NULL,
    sentiment      TEXT NOT NULL,
    confidence     REAL NOT NULL,
    reason         TEXT NOT NULL,
    path           TEXT NOT NULL,
    outcome        TEXT NOT NULL,
    ticket_numbers TEXT NOT NULL,
    response       TEXT NOT NULL,
    status         TEXT NOT NULL,
    latency_ms     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_steps (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    interaction_id INTEGER NOT NULL REFERENCES interactions(id) ON DELETE CASCADE,
    agent          TEXT NOT NULL,
    action         TEXT NOT NULL,
    mode           TEXT NOT NULL,
    status         TEXT NOT NULL,
    prompt         TEXT NOT NULL,
    output         TEXT NOT NULL,
    model          TEXT NOT NULL,
    tokens         INTEGER NOT NULL,
    latency_ms     REAL NOT NULL,
    error          TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS user_feedback (
    interaction_id  INTEGER PRIMARY KEY REFERENCES interactions(id) ON DELETE CASCADE,
    created_at      TEXT NOT NULL,
    helpful         INTEGER NOT NULL,
    corrected_label TEXT,
    approved        INTEGER NOT NULL DEFAULT 0
);
"""

# Synthetic demo data. The names and issues are invented.
SYNTHETIC_TICKETS = [
    ("650932", "Asha Verma", "Net banking login kept failing after a password reset.", "Resolved"),
    ("412076", "Daniel Osei", "Duplicate charge on a debit card purchase.", "In Progress"),
    ("538214", "Mei Tanaka", "Replacement debit card has not arrived.", "Unresolved"),
    ("271903", "Asha Verma", "Monthly statement was missing from the mobile app.", "Resolved"),
    ("905467", "Luis Romero", "Transfer to a savings account is still pending.", "In Progress"),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SupportDatabase:
    def __init__(self, path: Path | str, seed: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            if seed:
                conn.executemany(
                    "INSERT OR IGNORE INTO support_tickets VALUES (?, ?, ?, ?, ?, ?)",
                    [(*ticket, _now(), _now()) for ticket in SYNTHETIC_TICKETS],
                )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(sql, params)]

    # Tickets

    def create_ticket(self, customer_name: str, issue: str, max_attempts: int = 20) -> str:
        """Insert an unresolved ticket and return its new, unique 6-digit number."""
        now = _now()
        with self._connect() as conn:
            for _ in range(max_attempts):
                number = str(100_000 + secrets.randbelow(900_000))
                cursor = conn.execute(
                    "INSERT INTO support_tickets VALUES (?, ?, ?, 'Unresolved', ?, ?) "
                    "ON CONFLICT(ticket_number) DO NOTHING",
                    (number, customer_name or "Unknown", issue, now, now),
                )
                if cursor.rowcount == 1:
                    return number
        raise RuntimeError("Could not generate a unique ticket number.")

    def get_ticket(self, ticket_number: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM support_tickets WHERE ticket_number = ?", (ticket_number,))
        return rows[0] if rows else None

    def update_ticket_status(self, ticket_number: str, status: str) -> bool:
        if status not in TICKET_STATUSES:
            raise ValueError(f"Unknown ticket status: {status}")
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE support_tickets SET status = ?, updated_at = ? WHERE ticket_number = ?",
                (status, _now(), ticket_number),
            )
            return cursor.rowcount == 1

    def list_tickets(self) -> list[dict[str, Any]]:
        return self._rows("SELECT * FROM support_tickets ORDER BY created_at DESC, ticket_number")

    # Logs

    def log_interaction(self, result: InteractionResult, source: str) -> int:
        c = result.classification
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO interactions (created_at, source, customer_name, message, label, sentiment, "
                "confidence, reason, path, outcome, ticket_numbers, response, status, latency_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _now(), source, result.customer_name, result.message, c.label, c.sentiment,
                    c.confidence, c.reason, result.path_text, result.outcome,
                    ", ".join(result.ticket_numbers), result.response, result.status, result.latency_ms,
                ),
            )
            interaction_id = int(cursor.lastrowid)
            conn.executemany(
                "INSERT INTO agent_steps (interaction_id, agent, action, mode, status, prompt, output, "
                "model, tokens, latency_ms, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (interaction_id, s.agent, s.action, s.mode, s.status, s.prompt, s.output,
                     s.model, s.tokens, s.latency_ms, s.error)
                    for s in result.steps
                ],
            )
        return interaction_id

    def list_interactions(self, limit: int = 500) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT i.*, f.helpful, f.corrected_label FROM interactions i "
            "LEFT JOIN user_feedback f ON f.interaction_id = i.id ORDER BY i.id DESC LIMIT ?",
            (limit,),
        )

    def get_steps(self, interaction_id: int) -> list[dict[str, Any]]:
        return self._rows("SELECT * FROM agent_steps WHERE interaction_id = ? ORDER BY id", (interaction_id,))

    def agent_stats(self) -> list[dict[str, Any]]:
        """Runs per agent, where a run takes the worst status of its steps."""
        return self._rows(
            """
            WITH runs AS (
                SELECT agent, interaction_id,
                       MAX(CASE status WHEN 'failed' THEN 2 WHEN 'degraded' THEN 1 ELSE 0 END) AS worst,
                       SUM(latency_ms) AS latency_ms, SUM(tokens) AS tokens
                FROM agent_steps GROUP BY agent, interaction_id
            )
            SELECT agent, COUNT(*) AS runs, SUM(worst = 0) AS ok, SUM(worst = 1) AS degraded,
                   SUM(worst = 2) AS failed, AVG(worst = 0) AS success_rate,
                   AVG(latency_ms) AS avg_latency_ms, SUM(tokens) AS tokens
            FROM runs GROUP BY agent ORDER BY agent
            """
        )

    # User feedback

    def save_feedback(self, interaction_id: int, helpful: bool, corrected_label: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO user_feedback (interaction_id, created_at, helpful, corrected_label) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(interaction_id) DO UPDATE SET "
                "created_at = excluded.created_at, helpful = excluded.helpful, "
                "corrected_label = excluded.corrected_label, approved = 0",
                (interaction_id, _now(), int(helpful), corrected_label),
            )

    def list_corrections(self) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT f.interaction_id, i.message, i.label AS predicted_label, f.corrected_label, f.approved "
            "FROM user_feedback f JOIN interactions i ON i.id = f.interaction_id "
            "WHERE f.corrected_label IS NOT NULL AND f.corrected_label != i.label ORDER BY f.created_at DESC"
        )

    def set_correction_approved(self, interaction_id: int, corrected_label: str, approved: bool) -> None:
        """Update the approval, unless the correction has changed since the reviewer saw it."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE user_feedback SET approved = ? WHERE interaction_id = ? AND corrected_label = ?",
                (int(approved), interaction_id, corrected_label),
            )

    def approved_examples(self, limit: int = 8) -> list[tuple[str, str]]:
        """Reviewer-approved corrections, used as extra classifier examples."""
        return [
            (row["message"], row["corrected_label"]) for row in self.list_corrections() if row["approved"]
        ][:limit]
