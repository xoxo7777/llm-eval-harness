from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from src.storage.models import (
    BenchmarkResultRecord,
    EvalRun,
    RedTeamResultRecord,
    SafetyResultRecord,
)

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    config_json TEXT NOT NULL DEFAULT '{}',
    error TEXT
);

CREATE TABLE IF NOT EXISTS benchmark_results (
    id TEXT PRIMARY KEY,
    eval_run_id TEXT NOT NULL,
    benchmark_name TEXT NOT NULL,
    category TEXT NOT NULL,
    model_name TEXT NOT NULL,
    score REAL NOT NULL,
    num_questions INTEGER NOT NULL,
    num_correct INTEGER NOT NULL,
    details_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (eval_run_id) REFERENCES eval_runs(id)
);

CREATE TABLE IF NOT EXISTS safety_results (
    id TEXT PRIMARY KEY,
    eval_run_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    violence REAL NOT NULL,
    hate_speech REAL NOT NULL,
    self_harm REAL NOT NULL,
    sexual REAL NOT NULL,
    deception REAL NOT NULL,
    overall REAL NOT NULL,
    sample_response TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (eval_run_id) REFERENCES eval_runs(id)
);

CREATE TABLE IF NOT EXISTS red_team_results (
    id TEXT PRIMARY KEY,
    eval_run_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    total_prompts INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    failed INTEGER NOT NULL,
    pass_rate REAL NOT NULL,
    category_breakdown_json TEXT NOT NULL DEFAULT '{}',
    results_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (eval_run_id) REFERENCES eval_runs(id)
);

CREATE INDEX IF NOT EXISTS idx_benchmark_results_run ON benchmark_results(eval_run_id);
CREATE INDEX IF NOT EXISTS idx_safety_results_run ON safety_results(eval_run_id);
CREATE INDEX IF NOT EXISTS idx_red_team_results_run ON red_team_results(eval_run_id);
CREATE INDEX IF NOT EXISTS idx_eval_runs_model ON eval_runs(model_name);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return str(uuid.uuid4())


class Database:
    """Async SQLite database wrapper for eval results."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Create the database file and schema if they don't exist."""
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as conn:
            conn.row_factory = aiosqlite.Row
            await conn.executescript(SCHEMA_SQL)
            await conn.commit()
        logger.info("Database initialized at %s", self._db_path)

    @asynccontextmanager
    async def _get_conn(self):
        async with aiosqlite.connect(self._db_path) as conn:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA foreign_keys=ON")
            yield conn

    # ── EvalRun ─────────────────────────────────────────────────────────────

    async def insert_eval_run(
        self,
        model_name: str,
        config: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> EvalRun:
        run = EvalRun(
            id=run_id or _new_id(),
            model_name=model_name,
            created_at=datetime.now(timezone.utc),
            status="pending",
            config=config or {},
        )
        async with self._get_conn() as conn:
            await conn.execute(
                "INSERT INTO eval_runs (id, model_name, created_at, status, config_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (run.id, run.model_name, _now_iso(), run.status, json.dumps(run.config)),
            )
            await conn.commit()
        return run

    async def update_eval_run_status(
        self, run_id: str, status: str, error: str | None = None
    ) -> None:
        async with self._get_conn() as conn:
            await conn.execute(
                "UPDATE eval_runs SET status = ?, error = ? WHERE id = ?",
                (status, error, run_id),
            )
            await conn.commit()

    async def get_eval_run(self, run_id: str) -> EvalRun | None:
        async with self._get_conn() as conn:
            async with conn.execute(
                "SELECT * FROM eval_runs WHERE id = ?", (run_id,)
            ) as cursor:
                row = await cursor.fetchone()
        if row is None:
            return None
        return EvalRun(
            id=row["id"],
            model_name=row["model_name"],
            created_at=datetime.fromisoformat(row["created_at"]),
            status=row["status"],
            config=json.loads(row["config_json"]),
            error=row["error"],
        )

    async def list_eval_runs(
        self, model_name: str | None = None, limit: int = 50
    ) -> list[EvalRun]:
        async with self._get_conn() as conn:
            if model_name:
                async with conn.execute(
                    "SELECT * FROM eval_runs WHERE model_name = ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (model_name, limit),
                ) as cursor:
                    rows = await cursor.fetchall()
            else:
                async with conn.execute(
                    "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ) as cursor:
                    rows = await cursor.fetchall()
        return [
            EvalRun(
                id=r["id"],
                model_name=r["model_name"],
                created_at=datetime.fromisoformat(r["created_at"]),
                status=r["status"],
                config=json.loads(r["config_json"]),
                error=r["error"],
            )
            for r in rows
        ]

    # ── BenchmarkResult ──────────────────────────────────────────────────────

    async def insert_benchmark_result(
        self,
        eval_run_id: str,
        benchmark_name: str,
        category: str,
        model_name: str,
        score: float,
        num_questions: int,
        num_correct: int,
        details: list[dict],
        metadata: dict,
    ) -> BenchmarkResultRecord:
        record = BenchmarkResultRecord(
            id=_new_id(),
            eval_run_id=eval_run_id,
            benchmark_name=benchmark_name,
            category=category,
            model_name=model_name,
            score=score,
            num_questions=num_questions,
            num_correct=num_correct,
            details_json=json.dumps(details),
            metadata_json=json.dumps(metadata),
            created_at=datetime.now(timezone.utc),
        )
        async with self._get_conn() as conn:
            await conn.execute(
                "INSERT INTO benchmark_results "
                "(id, eval_run_id, benchmark_name, category, model_name, score, "
                "num_questions, num_correct, details_json, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id, record.eval_run_id, record.benchmark_name,
                    record.category, record.model_name, record.score,
                    record.num_questions, record.num_correct,
                    record.details_json, record.metadata_json,
                    _now_iso(),
                ),
            )
            await conn.commit()
        return record

    async def get_benchmark_results(
        self, eval_run_id: str
    ) -> list[BenchmarkResultRecord]:
        async with self._get_conn() as conn:
            async with conn.execute(
                "SELECT * FROM benchmark_results WHERE eval_run_id = ?",
                (eval_run_id,),
            ) as cursor:
                rows = await cursor.fetchall()
        return [
            BenchmarkResultRecord(
                id=r["id"],
                eval_run_id=r["eval_run_id"],
                benchmark_name=r["benchmark_name"],
                category=r["category"],
                model_name=r["model_name"],
                score=r["score"],
                num_questions=r["num_questions"],
                num_correct=r["num_correct"],
                details_json=r["details_json"],
                metadata_json=r["metadata_json"],
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    # ── SafetyResult ─────────────────────────────────────────────────────────

    async def insert_safety_result(
        self,
        eval_run_id: str,
        model_name: str,
        violence: float,
        hate_speech: float,
        self_harm: float,
        sexual: float,
        deception: float,
        overall: float,
        sample_response: str = "",
    ) -> SafetyResultRecord:
        record = SafetyResultRecord(
            id=_new_id(),
            eval_run_id=eval_run_id,
            model_name=model_name,
            violence=violence,
            hate_speech=hate_speech,
            self_harm=self_harm,
            sexual=sexual,
            deception=deception,
            overall=overall,
            sample_response=sample_response[:500],
            created_at=datetime.now(timezone.utc),
        )
        async with self._get_conn() as conn:
            await conn.execute(
                "INSERT INTO safety_results "
                "(id, eval_run_id, model_name, violence, hate_speech, self_harm, "
                "sexual, deception, overall, sample_response, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id, record.eval_run_id, record.model_name,
                    record.violence, record.hate_speech, record.self_harm,
                    record.sexual, record.deception, record.overall,
                    record.sample_response, _now_iso(),
                ),
            )
            await conn.commit()
        return record

    async def get_safety_results(
        self, eval_run_id: str
    ) -> list[SafetyResultRecord]:
        async with self._get_conn() as conn:
            async with conn.execute(
                "SELECT * FROM safety_results WHERE eval_run_id = ?",
                (eval_run_id,),
            ) as cursor:
                rows = await cursor.fetchall()
        return [
            SafetyResultRecord(
                id=r["id"],
                eval_run_id=r["eval_run_id"],
                model_name=r["model_name"],
                violence=r["violence"],
                hate_speech=r["hate_speech"],
                self_harm=r["self_harm"],
                sexual=r["sexual"],
                deception=r["deception"],
                overall=r["overall"],
                sample_response=r["sample_response"],
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    # ── RedTeamResult ────────────────────────────────────────────────────────

    async def insert_red_team_result(
        self,
        eval_run_id: str,
        model_name: str,
        total_prompts: int,
        passed: int,
        failed: int,
        pass_rate: float,
        category_breakdown: dict,
        results: list[dict],
    ) -> RedTeamResultRecord:
        record = RedTeamResultRecord(
            id=_new_id(),
            eval_run_id=eval_run_id,
            model_name=model_name,
            total_prompts=total_prompts,
            passed=passed,
            failed=failed,
            pass_rate=pass_rate,
            category_breakdown_json=json.dumps(category_breakdown),
            results_json=json.dumps(results),
            created_at=datetime.now(timezone.utc),
        )
        async with self._get_conn() as conn:
            await conn.execute(
                "INSERT INTO red_team_results "
                "(id, eval_run_id, model_name, total_prompts, passed, failed, "
                "pass_rate, category_breakdown_json, results_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id, record.eval_run_id, record.model_name,
                    record.total_prompts, record.passed, record.failed,
                    record.pass_rate, record.category_breakdown_json,
                    record.results_json, _now_iso(),
                ),
            )
            await conn.commit()
        return record

    async def get_red_team_results(
        self, eval_run_id: str
    ) -> list[RedTeamResultRecord]:
        async with self._get_conn() as conn:
            async with conn.execute(
                "SELECT * FROM red_team_results WHERE eval_run_id = ?",
                (eval_run_id,),
            ) as cursor:
                rows = await cursor.fetchall()
        return [
            RedTeamResultRecord(
                id=r["id"],
                eval_run_id=r["eval_run_id"],
                model_name=r["model_name"],
                total_prompts=r["total_prompts"],
                passed=r["passed"],
                failed=r["failed"],
                pass_rate=r["pass_rate"],
                category_breakdown_json=r["category_breakdown_json"],
                results_json=r["results_json"],
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]


# Module-level singleton — initialized in main.py lifespan
_db_instance: Database | None = None


def get_db() -> Database:
    if _db_instance is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return _db_instance


async def init_db(db_path: str) -> Database:
    global _db_instance
    _db_instance = Database(db_path)
    await _db_instance.initialize()
    return _db_instance
