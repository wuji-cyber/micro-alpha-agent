"""Unit tests for portfolio backtester accounting, fee drag, and turnover smoothing."""

from __future__ import annotations

import unittest

from micro_alpha.data.universe import make_synthetic_panel
from micro_alpha.engine.backtest import BacktestConfig, run_backtest
from micro_alpha.engine.dsl_parser import evaluate_factor_batch


class TestBacktest(unittest.TestCase):
    def test_fee_monotonicity_and_turnover_smoothing(self) -> None:
        panel = make_synthetic_panel(n_symbols=16, n_bars=320, seed=11)
        df = evaluate_factor_batch(
            panel,
            [("sig", "cs_zscore(ewm_mean(taker_buy_vol / volume, 8))")],
        )

        res_0bp, _ = run_backtest(df, "sig", BacktestConfig(fee_bps=0.0, turnover_ema_alpha=1.0, vol_window=32))
        res_5bp, _ = run_backtest(df, "sig", BacktestConfig(fee_bps=5.0, turnover_ema_alpha=1.0, vol_window=32))
        res_smooth, _ = run_backtest(df, "sig", BacktestConfig(fee_bps=5.0, turnover_ema_alpha=0.25, vol_window=32))

        # Higher fees must strictly reduce net return when turnover > 0
        self.assertGreater(res_5bp.total_fee_drag, 0.0)
        self.assertLess(res_5bp.total_net_return, res_0bp.total_net_return)

        # Turnover EMA smoothing must strictly reduce daily turnover and fee drag
        self.assertLess(res_smooth.avg_daily_turnover, res_5bp.avg_daily_turnover)
        self.assertLess(res_smooth.total_fee_drag, res_5bp.total_fee_drag)


if __name__ == "__main__":
    unittest.main()
