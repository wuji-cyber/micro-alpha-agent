"""End-to-end unit test for FactorAgentRunner, AST self-repair, and SQLite memory."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import polars as pl

from micro_alpha.agent.llm_client import MockLLMClient
from micro_alpha.agent.memory import ExperimentMemory
from micro_alpha.agent.runner import AdmissionConfig, FactorAgentRunner
from micro_alpha.data.universe import make_synthetic_panel
from micro_alpha.engine.ast_guard import ASTGuardConfig


class TestAgentClosedLoop(unittest.TestCase):
    def test_agent_blocks_leak_repairs_and_logs_sqlite(self) -> None:
        panel = make_synthetic_panel(n_symbols=14, n_bars=360, seed=19)
        ts = panel.select("timestamp").unique().sort("timestamp").get_column("timestamp")
        train_df = panel.filter(pl.col("timestamp") < ts[200])
        val_df = panel.filter(pl.col("timestamp") >= ts[200])

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_exp.db"
            mem = ExperimentMemory(db_path)
            runner = FactorAgentRunner(
                train_df=train_df,
                val_df=val_df,
                llm_client=MockLLMClient(),
                memory=mem,
                mode="full_closed_loop",
                guard_cfg=ASTGuardConfig(max_depth=6, max_nodes=18, max_constants=3),
                admission_cfg=AdmissionConfig(
                    min_val_rank_ic=0.005,
                    min_val_icir=0.05,
                    min_oos_retention=0.20,
                    min_nw_tstat=0.5,
                    max_abs_corr=0.80,
                ),
                primary_horizon=4,
                max_repair_attempts=2,
                include_seed_zoo=True,
            )
            run_id, stats = runner.run(n_rounds=5)

            self.assertEqual(stats["total_rounds"], 5)
            # Round 1 emits a deliberate look-ahead leak -> must be caught under LEAK_VIOLATION and repaired
            self.assertGreaterEqual(stats["failure_breakdown"].get("LEAK_VIOLATION", 0), 1)
            self.assertGreater(stats["total_attempts"], 5)
            self.assertGreater(stats["ast_passed"], 0)
            self.assertIsNotNone(mem.get_run_stats(run_id))


if __name__ == "__main__":
    unittest.main()
