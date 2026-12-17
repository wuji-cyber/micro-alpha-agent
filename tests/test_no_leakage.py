"""Strict causal / anti-leakage unit tests.

Core invariant:
If EVERY price, volume, taker-flow, OI, funding, and benchmark value strictly AFTER
timestamp `T` is randomly scrambled or multiplied by 100x, then:
  1. Point-in-Time `in_universe` flags at all `t <= T` MUST be bit-for-bit identical.
  2. All 25 seed microstructure factors (including Polars rolling, cross-sectional rank/zscore/
     neutralize, and Numba ts_rank/ts_decay/ts_slope/ts_corr/ts_beta_resid) at all `t <= T`
     MUST match with max_abs_diff == 0.0.
"""

from __future__ import annotations

import unittest

import numpy as np
import polars as pl

from micro_alpha.data.universe import build_point_in_time_universe, make_synthetic_panel
from micro_alpha.engine.dsl_parser import evaluate_factor_batch
from micro_alpha.engine.seed_factors import SEED_FACTORS


class TestNoLeakage(unittest.TestCase):
    def test_future_perturbation_causes_zero_change_in_past(self) -> None:
        base = make_synthetic_panel(n_symbols=16, n_bars=260, seed=7)
        ts_sorted = base.select("timestamp").unique().sort("timestamp").get_column("timestamp")
        cutoff = ts_sorted[160]

        # Scramble ALL raw market columns strictly after `cutoff`
        rng = np.random.default_rng(999)
        is_future = base.get_column("timestamp").to_numpy() > cutoff
        n_fut = int(np.sum(is_future))

        corrupted = base.clone()
        for col in [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_vol",
            "count",
            "taker_buy_vol",
            "taker_buy_quote_vol",
            "funding_rate",
            "oi",
            "mkt_ret",
        ]:
            arr = corrupted.get_column(col).to_numpy().copy()
            if col in ("funding_rate", "mkt_ret"):
                arr[is_future] = rng.normal(0.0, 0.5, size=n_fut)
            else:
                arr[is_future] = np.abs(arr[is_future] * rng.uniform(0.05, 50.0, size=n_fut)) + 1.0
            corrupted = corrupted.with_columns(pl.Series(name=col, values=arr, dtype=pl.Float64))

        # Recompute Point-in-Time dynamic universe on both clean and future-scrambled data
        u_clean = build_point_in_time_universe(
            base.drop("in_universe"),
            top_n=12,
            liquidity_lookback_bars=64,
            rebalance_bars=32,
            min_history_bars=16,
            min_daily_quote_vol=0.0,
        )
        u_corr = build_point_in_time_universe(
            corrupted.drop("in_universe"),
            top_n=12,
            liquidity_lookback_bars=64,
            rebalance_bars=32,
            min_history_bars=16,
            min_daily_quote_vol=0.0,
        )

        # Evaluate ALL 25 seed factors on both panels
        seed_pairs = [(sf.name, sf.expression) for sf in SEED_FACTORS]
        f_clean = evaluate_factor_batch(u_clean, seed_pairs).filter(pl.col("timestamp") <= cutoff)
        f_corr = evaluate_factor_batch(u_corr, seed_pairs).filter(pl.col("timestamp") <= cutoff)

        # 1. Universe mask must be identical for t <= cutoff
        np.testing.assert_array_equal(
            f_clean.get_column("in_universe").to_numpy(),
            f_corr.get_column("in_universe").to_numpy(),
            err_msg="Look-ahead bias detected in Point-in-Time universe construction!",
        )

        # 2. Every single seed factor must be genuinely populated AND have 0.0 difference for t <= cutoff
        uni_mask = f_clean.get_column("in_universe").to_numpy().astype(bool)
        for sf in SEED_FACTORS:
            a = f_clean.get_column(sf.name).to_numpy()
            b = f_corr.get_column(sf.name).to_numpy()
            nan_match = np.isnan(a) == np.isnan(b)
            self.assertTrue(
                bool(np.all(nan_match)),
                f"NaN mask mismatch at t <= cutoff for factor '{sf.name}'!",
            )
            valid = ~np.isnan(a)
            uni_valid = valid & uni_mask
            cov = float(np.sum(uni_valid) / max(1, np.sum(uni_mask)))
            self.assertGreater(
                cov,
                0.50,
                f"Factor '{sf.name}' has unexpectedly low coverage ({cov:.2%}); check window staging!",
            )
            self.assertGreater(
                float(np.std(a[uni_valid])),
                1e-6,
                f"Factor '{sf.name}' collapsed to constant values!",
            )
            max_diff = float(np.max(np.abs(a[valid] - b[valid])))
            self.assertLessEqual(
                max_diff,
                1e-12,
                f"Future leakage detected in factor '{sf.name}': max_diff={max_diff}",
            )


if __name__ == "__main__":
    unittest.main()
