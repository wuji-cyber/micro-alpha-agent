"""SQLite structured experiment memory for closed-loop factor mining & attribution."""

from __future__ import annotations

from contextlib import closing
import datetime as dt
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CandidateRecord:
    run_id: str
    round_idx: int
    attempt_idx: int
    factor_name: str
    family: str
    hypothesis: str
    expression: str
    ast_ok: bool
    ast_reason: str
    ast_depth: int
    ast_nodes: int
    ast_max_jaccard: float
    train_ic: float | None = None
    val_ic: float | None = None
    val_icir: float | None = None
    val_tstat: float | None = None
    oos_retention: float | None = None
    implied_turnover: float | None = None
    max_zoo_corr: float | None = None
    most_corr_factor: str | None = None
    verdict: str = "REJECT"  # ACCEPT | REJECT
    failure_tag: str = "NONE"
    prompt_tokens: int = 0
    cache_hit_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class ExperimentMemory:
    """Persistent SQLite store for multi-round factor research and ablation analytics."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return closing(conn)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        mode TEXT NOT NULL,
                        model TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        config_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS candidates (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        round_idx INTEGER NOT NULL,
                        attempt_idx INTEGER NOT NULL,
                        factor_name TEXT NOT NULL,
                        family TEXT NOT NULL,
                        hypothesis TEXT NOT NULL,
                        expression TEXT NOT NULL,
                        ast_ok INTEGER NOT NULL,
                        ast_reason TEXT NOT NULL,
                        ast_depth INTEGER NOT NULL,
                        ast_nodes INTEGER NOT NULL,
                        ast_max_jaccard REAL NOT NULL,
                        train_ic REAL,
                        val_ic REAL,
                        val_icir REAL,
                        val_tstat REAL,
                        oos_retention REAL,
                        implied_turnover REAL,
                        max_zoo_corr REAL,
                        most_corr_factor TEXT,
                        verdict TEXT NOT NULL,
                        failure_tag TEXT NOT NULL,
                        prompt_tokens INTEGER NOT NULL,
                        cache_hit_tokens INTEGER NOT NULL,
                        completion_tokens INTEGER NOT NULL,
                        cost_usd REAL NOT NULL,
                        latency_ms REAL NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (run_id) REFERENCES runs(run_id)
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_cand_run ON candidates(run_id, verdict)")

    def register_run(self, run_id: str, mode: str, model: str, config: dict[str, Any]) -> None:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO runs(run_id, mode, model, created_at, config_json) VALUES (?, ?, ?, ?, ?)",
                    (run_id, mode, model, now, json.dumps(config, ensure_ascii=False)),
                )

    def log_candidate(self, rec: CandidateRecord) -> None:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO candidates (
                        run_id, round_idx, attempt_idx, factor_name, family, hypothesis, expression,
                        ast_ok, ast_reason, ast_depth, ast_nodes, ast_max_jaccard,
                        train_ic, val_ic, val_icir, val_tstat, oos_retention, implied_turnover,
                        max_zoo_corr, most_corr_factor, verdict, failure_tag,
                        prompt_tokens, cache_hit_tokens, completion_tokens, cost_usd, latency_ms, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.run_id,
                        rec.round_idx,
                        rec.attempt_idx,
                        rec.factor_name,
                        rec.family,
                        rec.hypothesis,
                        rec.expression,
                        int(rec.ast_ok),
                        rec.ast_reason,
                        rec.ast_depth,
                        rec.ast_nodes,
                        rec.ast_max_jaccard,
                        rec.train_ic,
                        rec.val_ic,
                        rec.val_icir,
                        rec.val_tstat,
                        rec.oos_retention,
                        rec.implied_turnover,
                        rec.max_zoo_corr,
                        rec.most_corr_factor,
                        rec.verdict,
                        rec.failure_tag,
                        rec.prompt_tokens,
                        rec.cache_hit_tokens,
                        rec.completion_tokens,
                        rec.cost_usd,
                        rec.latency_ms,
                        now,
                    ),
                )

    def get_accepted_factors(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT factor_name, family, hypothesis, expression, train_ic, val_ic, val_icir, val_tstat, max_zoo_corr
                FROM candidates
                WHERE run_id = ? AND verdict = 'ACCEPT'
                ORDER BY ABS(val_icir) DESC
                """,
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_top_successes(self, run_id: str, limit: int = 8) -> list[dict[str, Any]]:
        return self.get_accepted_factors(run_id)[:limit]

    def get_recent_failures(self, run_id: str, limit: int = 8) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT factor_name, family, expression, failure_tag, ast_reason,
                       train_ic, val_ic, val_icir, max_zoo_corr, most_corr_factor
                FROM candidates
                WHERE run_id = ? AND verdict != 'ACCEPT'
                ORDER BY id DESC
                LIMIT ?
                """,
                (run_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_run_stats(self, run_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_attempts,
                    COUNT(DISTINCT round_idx) AS total_rounds,
                    SUM(CASE WHEN ast_ok = 1 THEN 1 ELSE 0 END) AS ast_passed,
                    SUM(CASE WHEN verdict = 'ACCEPT' THEN 1 ELSE 0 END) AS accepted_count,
                    SUM(prompt_tokens) AS prompt_tokens,
                    SUM(cache_hit_tokens) AS cache_hit_tokens,
                    SUM(completion_tokens) AS completion_tokens,
                    SUM(cost_usd) AS total_cost_usd,
                    AVG(latency_ms) AS avg_latency_ms
                FROM candidates
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
            tag_rows = conn.execute(
                """
                SELECT failure_tag, COUNT(*) AS cnt
                FROM candidates
                WHERE run_id = ? AND verdict != 'ACCEPT'
                GROUP BY failure_tag
                """,
                (run_id,),
            ).fetchall()

        stats = dict(row) if row is not None else {}
        stats["failure_breakdown"] = {r["failure_tag"]: int(r["cnt"]) for r in tag_rows}
        return stats
