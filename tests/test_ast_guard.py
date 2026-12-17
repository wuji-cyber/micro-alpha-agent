"""Unit tests for AST Triple Guardrail (anti-leakage, complexity, AST Jaccard originality)."""

from __future__ import annotations

import unittest

from micro_alpha.engine.ast_guard import ASTGuard, ASTGuardConfig
from micro_alpha.engine.seed_factors import SEED_FACTORS


class TestASTGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = ASTGuard(
            ASTGuardConfig(
                max_depth=5,
                max_nodes=15,
                max_constants=3,
                min_window=2,
                max_window=288,
                max_ast_jaccard=0.75,
            )
        )

    def test_blocks_negative_lag_lookahead(self) -> None:
        res = self.guard.validate("cs_rank(ts_delay(close, -1) / close)")
        self.assertFalse(res.ok)
        self.assertEqual(res.reason_code, "LEAK_VIOLATION")

    def test_blocks_forward_label_column_access(self) -> None:
        res = self.guard.validate("cs_zscore(fwd_ret_4)")
        self.assertFalse(res.ok)
        self.assertEqual(res.reason_code, "LEAK_VIOLATION")

    def test_blocks_arbitrary_code_and_attributes(self) -> None:
        for bad in [
            "__import__('os').system('echo hi')",
            "close.shift(-1)",
            "(lambda x: x)(close)",
        ]:
            res = self.guard.validate(bad)
            self.assertFalse(res.ok, f"Should have blocked: {bad}")

    def test_blocks_excessive_complexity(self) -> None:
        deep_expr = "cs_rank(ts_mean(ts_std(ts_decay(ts_rank(close, 16), 8), 12), 6))"
        res = self.guard.validate(deep_expr, enforce_complexity=True)
        self.assertFalse(res.ok)
        self.assertEqual(res.reason_code, "TOO_COMPLEX")

    def test_blocks_window_tweaked_near_duplicate(self) -> None:
        base_expr = "cs_zscore(ts_mean(taker_buy_vol / volume, 24))"
        tweaked = "cs_zscore(ts_mean(taker_buy_vol / volume, 26))"
        existing = {"of_tbr_zscore_24": self.guard.extract_subtrees(base_expr)}
        res = self.guard.validate(tweaked, existing_subtrees=existing, enforce_originality=True)
        self.assertFalse(res.ok)
        self.assertEqual(res.reason_code, "AST_DUPLICATE")
        self.assertEqual(res.most_similar_factor, "of_tbr_zscore_24")

    def test_all_seed_factors_pass_anti_leakage(self) -> None:
        for sf in SEED_FACTORS:
            res = self.guard.validate(sf.expression, enforce_complexity=False, enforce_originality=False)
            self.assertTrue(res.ok, f"Seed factor '{sf.name}' failed guard: {res.message}")


if __name__ == "__main__":
    unittest.main()
