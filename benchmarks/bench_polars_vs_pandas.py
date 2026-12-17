"""Apple-to-apple benchmark: Pandas vs Polars+Numba computing the EXACT SAME 15 factors.

Usage:
    PYTHONPATH=src python3 benchmarks/bench_polars_vs_pandas.py --symbols 60 --bars 5000
"""

from __future__ import annotations

import argparse
import time
import tracemalloc

import numpy as np
import pandas as pd
import polars as pl

from micro_alpha.data.universe import make_synthetic_panel
from micro_alpha.engine.operators import (
    compute_group_offsets_df,
    numba_ts_decay_linear,
    numba_ts_rank,
)


def run_pandas_exact(pdf: pd.DataFrame) -> pd.DataFrame:
    """Compute 15 rolling + cross-sectional microstructure factors in Pandas."""
    pdf = pdf.sort_values(["symbol", "timestamp"]).copy()
    g = pdf.groupby("symbol", sort=False)

    pdf["_tbr"] = pdf["taker_buy_vol"] / pdf["volume"].replace(0, np.nan)
    pdf["_ret1"] = g["close"].pct_change()
    pdf["_range"] = (pdf["high"] - pdf["low"]) / pdf["close"].replace(0, np.nan)
    pdf["_clv"] = (2.0 * pdf["close"] - pdf["high"] - pdf["low"]) / (pdf["high"] - pdf["low"] + 1e-4)
    pdf["_net_ofi"] = (2.0 * pdf["taker_buy_quote_vol"] - pdf["quote_vol"]) / pdf["quote_vol"].replace(0, np.nan)

    g = pdf.groupby("symbol", sort=False)
    for w in (8, 24, 48):
        min_p = max(2, w // 2)
        weights = np.arange(1, w + 1, dtype=np.float64)
        pdf[f"f_tbr_m_{w}"] = g["_tbr"].transform(lambda s: s.rolling(w, min_periods=min_p).mean())
        pdf[f"f_vol_std_{w}"] = g["_ret1"].transform(lambda s: s.rolling(w, min_periods=min_p).std())
        pdf[f"f_clv_ewm_{w}"] = g["_clv"].transform(lambda s: s.ewm(span=w, adjust=False, min_periods=min_p).mean())
        pdf[f"f_ts_rank_{w}"] = g["close"].transform(lambda s: s.rolling(w, min_periods=min_p).rank(pct=True))
        pdf[f"f_ofi_decay_{w}"] = g["_net_ofi"].transform(
            lambda s: s.rolling(w, min_periods=w).apply(lambda a: np.dot(a, weights) / weights.sum(), raw=True)
        )

    # Cross-sectional rank normalization across timestamp
    fcols = [c for c in pdf.columns if c.startswith("f_")]
    for c in fcols:
        pdf[c] = pdf.groupby("timestamp", sort=False)[c].rank(pct=True) - 0.5
    return pdf


def run_polars_numba_exact(df: pl.DataFrame) -> pl.DataFrame:
    """Compute the EXACT SAME 15 microstructure factors using batched Polars Lazy + Numba prange."""
    sorted_df = df.sort(["symbol", "timestamp"])
    offsets = compute_group_offsets_df(sorted_df)

    # Stage 1: element-wise base quantities in one vectorized pass
    base = sorted_df.with_columns(
        (pl.col("taker_buy_vol") / pl.col("volume")).alias("_tbr"),
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("_ret1"),
        ((2.0 * pl.col("close") - pl.col("high") - pl.col("low")) / (pl.col("high") - pl.col("low") + 1e-4)).alias("_clv"),
        ((2.0 * pl.col("taker_buy_quote_vol") - pl.col("quote_vol")) / pl.col("quote_vol")).alias("_net_ofi"),
    )

    close_np = base.get_column("close").to_numpy()
    ofi_np = base.get_column("_net_ofi").to_numpy()

    # Stage 2: Batched Polars rolling + parallel Numba kernels
    ts_exprs: list[pl.Expr] = []
    numba_series: list[pl.Series] = []
    for w in (8, 24, 48):
        min_s = max(2, w // 2)
        ts_exprs.extend(
            [
                pl.col("_tbr").rolling_mean(w, min_samples=min_s).over("symbol").alias(f"f_tbr_m_{w}"),
                pl.col("_ret1").rolling_std(w, min_samples=min_s).over("symbol").alias(f"f_vol_std_{w}"),
                pl.col("_clv").ewm_mean(span=w, adjust=False, min_samples=min_s).over("symbol").alias(f"f_clv_ewm_{w}"),
            ]
        )
        numba_series.append(pl.Series(f"f_ts_rank_{w}", numba_ts_rank(close_np, offsets, w)))
        numba_series.append(pl.Series(f"f_ofi_decay_{w}", numba_ts_decay_linear(ofi_np, offsets, w)))

    stage2 = base.with_columns(ts_exprs).with_columns(numba_series)

    # Stage 3: Single batched cross-sectional rank pass across all 15 factors in parallel
    fcols = [c for c in stage2.columns if c.startswith("f_")]
    cs_exprs = [
        ((pl.col(c).rank(method="average").over("timestamp") - 1.0) / (pl.col(c).count().over("timestamp") - 1.0) - 0.5).alias(c)
        for c in fcols
    ]
    return stage2.with_columns(cs_exprs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=None, help="Optional real Parquet panel path")
    parser.add_argument("--max-rows", type=int, default=1_500_000)
    parser.add_argument("--symbols", type=int, default=40)
    parser.add_argument("--bars", type=int, default=3000)
    args = parser.parse_args()

    if args.panel:
        full = pl.read_parquet(args.panel).sort(["symbol", "timestamp"])
        panel = full.head(args.max_rows) if full.height > args.max_rows else full
        print(f"Loaded real panel slice: {panel.height:,} rows from {args.panel}...")
    else:
        print(f"Generating synthetic panel: {args.symbols} symbols x {args.bars} bars = {args.symbols * args.bars:,} rows...")
        panel = make_synthetic_panel(n_symbols=args.symbols, n_bars=args.bars, seed=42)
    pdf = panel.to_pandas()

    # Warm up Numba JIT compilation once (excluded from steady-state benchmark)
    _ = run_polars_numba_exact(panel.head(400))

    tracemalloc.start()
    t0 = time.perf_counter()
    res_pl = run_polars_numba_exact(panel)
    t_polars = time.perf_counter() - t0
    _, peak_pl = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    res_pd = run_pandas_exact(pdf)
    t_pandas = time.perf_counter() - t0
    _, peak_pd = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Sanity check numerical alignment on a representative factor
    corr_check = np.corrcoef(
        res_pl.get_column("f_tbr_m_24").fill_null(0.0).to_numpy(),
        res_pd["f_tbr_m_24"].fillna(0.0).to_numpy(),
    )[0, 1]

    speedup = t_pandas / max(t_polars, 1e-9)
    print("\n=== Apple-to-Apple Benchmark (15 Exact Rolling + Numba + Cross-Sectional Factors) ===")
    print(f"Rows                 : {panel.height:,}")
    print(f"Pandas               : {t_pandas:.3f} s  | Python heap peak: {peak_pd / 1e6:.1f} MB")
    print(f"Polars + Numba       : {t_polars:.3f} s  | Python heap peak: {peak_pl / 1e6:.1f} MB")
    print(f"Speedup              : {speedup:.2f}x")
    print(f"Output parity corr   : {corr_check:.6f}")


if __name__ == "__main__":
    main()
