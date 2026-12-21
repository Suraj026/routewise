import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from pydantic import TypeAdapter

from app.providers.pricing import PriceCatalog, estimate, get_price
from app.schemas import Generation, ModelRef, ProviderFailure, Usage
from evals.contracts import Attempt, Experiment, Identifier, Question, ResponseRow
from evals.prompts import build_request

MAX_ATTEMPTS = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiment (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    config TEXT NOT NULL,
    budget TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    request_id TEXT PRIMARY KEY,
    question_id TEXT NOT NULL REFERENCES questions(id),
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    number INTEGER NOT NULL,
    payload TEXT NOT NULL,
    reserved_usd TEXT NOT NULL,
    estimated_usd TEXT,
    retry_at TEXT,
    pending INTEGER NOT NULL DEFAULT 1,
    UNIQUE (question_id, provider, model_id, number)
);
CREATE TABLE IF NOT EXISTS terminals (
    question_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    request_id TEXT UNIQUE NOT NULL REFERENCES attempts(request_id),
    PRIMARY KEY (question_id, provider, model_id)
);
CREATE TABLE IF NOT EXISTS cooldowns (
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    ready_at TEXT NOT NULL,
    PRIMARY KEY (provider, model_id)
);
"""


class BudgetExceeded(RuntimeError):
    """The proposed dispatch would exceed the run's estimated spending limit."""


class UnresolvedAttempt(RuntimeError):
    """A request might already have reached the provider."""


class RetryDeferred(RuntimeError):
    def __init__(self, retry_at: datetime):
        self.retry_at = retry_at
        super().__init__(f"Retry deferred until {retry_at.isoformat()}")


def _path(run_id: str) -> Path:
    name = TypeAdapter(Identifier).validate_python(run_id, strict=True)
    return Path("data/runs") / f"{name}.sqlite3"


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("An aware timestamp is required")
    return value.astimezone(UTC)


def _committed(db: sqlite3.Connection) -> Decimal:
    """Include reservations for pending attempts and any unreported usage."""
    rows = db.execute("SELECT COALESCE(estimated_usd, reserved_usd) FROM attempts")
    return sum((Decimal(row[0]) for row in rows), Decimal(0))


class RunStore:
    """Open or recover a run. Use one active collector per database."""

    def __init__(self, run: Experiment, prices: PriceCatalog, *, budget_usd: Decimal):
        if not budget_usd.is_finite() or budget_usd < 0:
            raise ValueError("Invalid run budget")
        self.path = _path(run.run_id)
        self._run = run.model_copy(deep=True)
        self._budget = budget_usd
        self._prices = [
            get_price(prices, model, run.region, run.service_tier).model_copy(deep=True)
            for model in run.models
        ]
        config = json.dumps(
            {
                "experiment": run.model_dump(mode="json"),
                "prices": [price.model_dump(mode="json") for price in self._prices],
            },
            sort_keys=True,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT OR IGNORE INTO experiment VALUES (1, ?, ?)",
                (config, str(budget_usd)),
            )
            saved, limit = db.execute(
                "SELECT config, budget FROM experiment"
            ).fetchone()
            if saved != config or Decimal(limit) != budget_usd:
                raise ValueError("Experiment, prices or budget mismatch")

            # No response was committed. Preserve the reservation until reconciliation.
            pending = db.execute(
                "SELECT payload FROM attempts WHERE pending=1"
            ).fetchall()
            for (payload,) in pending:
                old = Attempt.model_validate_json(payload)
                unknown = old.model_copy(update={"interrupted": True})
                db.execute(
                    "UPDATE attempts SET payload=? WHERE request_id=?",
                    (unknown.model_dump_json(round_trip=True), old.request_id),
                )

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            yield db

    def committed_usd(self) -> Decimal:
        with closing(sqlite3.connect(self.path)) as db:
            return _committed(db)

    def history(self) -> list[Attempt]:
        """Return every dispatch, including retries and unresolved requests."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT payload FROM attempts ORDER BY rowid")
            return [Attempt.model_validate_json(row[0]) for row in rows]

    def ready_at(self, model: ModelRef) -> datetime | None:
        """Read the model-wide wait, including any wait saved before a restart."""
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT ready_at FROM cooldowns WHERE provider=? AND model_id=?",
                (model.provider, model.model_id),
            ).fetchone()
            return datetime.fromisoformat(row[0]) if row else None

    def reserve(
        self,
        question: Question,
        model: ModelRef,
        *,
        input_tokens: int,
        request_id: str,
        now: datetime | None = None,
    ) -> Attempt | None:
        """Commit before dispatch. A terminal question/model pair returns None."""
        if model not in self._run.models:
            raise ValueError("Unexpected model for this experiment")
        if type(input_tokens) is not int or input_tokens < 0:
            raise ValueError("A known nonnegative input token count is required")
        started = _utc(now or datetime.now(UTC))
        request = build_request(question, self._run)
        price = self._prices[self._run.models.index(model)].model_copy(deep=True)
        maximum = estimate(
            Usage(input_tokens=input_tokens, output_tokens=request.max_tokens), price
        )
        assert maximum is not None
        key = (question.question_id, model.provider, model.model_id)
        payload = question.model_dump_json(round_trip=True)

        with self._transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO questions VALUES (?, ?)", (key[0], payload)
            )
            saved = db.execute(
                "SELECT payload FROM questions WHERE id=?", (key[0],)
            ).fetchone()
            if saved[0] != payload:
                raise ValueError("Changed question for an existing ID")

            last = db.execute(
                """
                SELECT request_id, number, pending, retry_at FROM attempts
                WHERE question_id=? AND provider=? AND model_id=?
                ORDER BY number DESC LIMIT 1
            """,
                key,
            ).fetchone()
            number = 1
            if last:
                previous, number, pending, retry_at = last
                if pending:
                    raise UnresolvedAttempt(
                        f"Reconcile request {previous} before replay"
                    )
                if retry_at is None:
                    return None
                due = datetime.fromisoformat(retry_at)
                if started < due:
                    raise RetryDeferred(due)
                number += 1

            if db.execute(
                "SELECT 1 FROM attempts WHERE request_id=?", (request_id,)
            ).fetchone():
                raise ValueError("Duplicate request ID")
            if _committed(db) + maximum > self._budget:
                raise BudgetExceeded("Insufficient budget for the next attempt")

            attempt = Attempt(
                run_id=self._run.run_id,
                question_id=key[0],
                model=model,
                attempt_number=number,
                request_id=request_id,
                started_at=started,
                price=price,
            )
            db.execute(
                """
                INSERT INTO attempts
                (request_id, question_id, provider, model_id, number, payload, reserved_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    request_id,
                    *key,
                    number,
                    attempt.model_dump_json(round_trip=True),
                    str(maximum),
                ),
            )
            return attempt

    def release_unsent(self, attempt: Attempt) -> None:
        """Release only a fresh reservation when the caller has never dispatched."""
        if attempt.request_status != "in_flight":
            raise ValueError("Only a fresh reservation can be released")
        with self._transaction() as db:
            db.execute(
                "DELETE FROM attempts WHERE request_id=? AND pending=1 AND payload=?",
                (attempt.request_id, attempt.model_dump_json(round_trip=True)),
            )

    def finish(
        self,
        request_id: str,
        result: Generation | ProviderFailure,
        *,
        retry_at: datetime | None = None,
        ready_at: datetime | None = None,
    ) -> Attempt:
        """Save a result once. The runner must explicitly schedule a retry."""
        if not isinstance(result, (Generation, ProviderFailure)):
            raise TypeError("A provider result is required to finish an attempt")
        with self._transaction() as db:
            row = db.execute(
                "SELECT payload FROM attempts WHERE request_id=?", (request_id,)
            ).fetchone()
            if row is None:
                raise KeyError(request_id)
            previous = Attempt.model_validate_json(row[0])
            if previous.result is not None:
                if previous.result != result:
                    raise ValueError("Result conflicts with the saved response")
                return previous

            saved = Attempt(
                **previous.model_dump(
                    round_trip=True, exclude={"result", "interrupted"}
                ),
                result=result,
            )
            due = None
            if (
                isinstance(result, ProviderFailure)
                and result.retryable
                and saved.attempt_number < MAX_ATTEMPTS
                and retry_at is not None
            ):
                due = _utc(retry_at).isoformat()
            cost = saved.estimated_cost
            if ready_at is not None:
                db.execute(
                    "INSERT OR REPLACE INTO cooldowns VALUES (?, ?, ?)",
                    (
                        saved.model.provider,
                        saved.model.model_id,
                        _utc(ready_at).isoformat(),
                    ),
                )
            db.execute(
                """
                UPDATE attempts SET payload=?, estimated_usd=?, retry_at=?, pending=0
                WHERE request_id=?
            """,
                (
                    saved.model_dump_json(round_trip=True),
                    None if cost is None else str(cost),
                    due,
                    request_id,
                ),
            )
            if due is None:
                db.execute(
                    "INSERT INTO terminals VALUES (?, ?, ?, ?)",
                    (
                        saved.question_id,
                        saved.model.provider,
                        saved.model.model_id,
                        request_id,
                    ),
                )
            return saved


def read_matrix(run_id: str) -> list[ResponseRow]:
    """Read terminal outcomes in dispatch order without opening a collector."""
    path = _path(run_id)
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT q.payload, a.payload FROM terminals AS t
            JOIN attempts AS a ON a.request_id = t.request_id
            JOIN questions AS q ON q.id = t.question_id
            ORDER BY a.rowid
        """)
        return [
            ResponseRow(
                question=Question.model_validate_json(q),
                attempt=Attempt.model_validate_json(a),
            )
            for q, a in rows
        ]
