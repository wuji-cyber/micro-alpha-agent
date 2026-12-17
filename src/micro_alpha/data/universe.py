"""Point-in-Time universe builder, leak-free label construction, and synthetic test generator.

Key anti-leakage guarantees:
1. Dynamic Top-N liquidity universe uses strictly TRAILING quote_vol shifted by 1 bar
   (no survivorship bias, no future volume peeking).
2. Funding rate and OI metrics are merged with backward `join_asof` (only timestamps <= bar time).
3. Forward returns are computed open-to-open starting at `t+1`:
       fwd_ret_{H}(t) = open(t + 1 + H) / open(t + 1) - 1
   so signals observed at bar `t` close are executed at bar `t+1` open.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def build_point_in_time_universe(
    df: pl.DataFrame,
    top_n: int = 60,
    liquidity_lookback_bars: int = 2880,
    rebalance_bars: int = 672,
    min_history_bars: int = 480,
    min_daily_quote_vol: float = 5_000_000.0,
    bars_per_day: int = 96,
) -> pl.DataFrame:
    """Attach strictly causal `in_universe` boolean mask using trailing volume only."""
    df = df.sort(["symbol", "timestamp"])

    # Strictly causal trailing liquidity: shift(1) guarantees bar t's own volume is NOT used.
    df = df.with_columns(
        pl.col("quote_vol")
        .shift(1)
        .rolling_mean(window_size=liquidity_lookback_bars, min_samples=min_history_bars)
        .over("symbol")
        .mul(bars_per_day)
        .alias("_trailing_daily_qvol"),
        pl.int_range(0, pl.len()).over("symbol").alias("_sym_age"),
    )

    # Create discrete rebalance bucket id strictly from monotonically increasing timestamp index
    ts_map = (
        df.select("timestamp")
        .unique()
        .sort("timestamp")
        .with_row_index("_bar_idx")
        .with_columns((pl.col("_bar_idx") // rebalance_bars).alias("_rebal_bucket"))
    )
    df = df.join(ts_map, on="timestamp", how="left")

    # Snapshot liquidity at the FIRST bar of each rebalance bucket (strictly causal)
    bucket_first = (
        df.group_by(["_rebal_bucket", "symbol"])
        .agg(
            pl.col("_trailing_daily_qvol").first().alias("_snap_qvol"),
            pl.col("_sym_age").first().alias("_snap_age"),
        )
        .with_columns(
            pl.when(
                (pl.col("_snap_age") >= min_history_bars)
                & (pl.col("_snap_qvol") >= min_daily_quote_vol)
            )
            .then(pl.col("_snap_qvol"))
            .otherwise(None)
            .alias("_eligible_qvol")
        )
        .with_columns(
            pl.col("_eligible_qvol")
            .rank(method="ordinal", descending=True)
            .over("_rebal_bucket")
            .alias("_liq_rank")
        )
        .with_columns(
            (pl.col("_liq_rank").is_not_null() & (pl.col("_liq_rank") <= top_n)).alias("in_universe")
        )
        .select(["_rebal_bucket", "symbol", "in_universe"])
    )

    return (
        df.join(bucket_first, on=["_rebal_bucket", "symbol"], how="left")
        .with_columns(pl.col("in_universe").fill_null(False))
        .drop(["_trailing_daily_qvol", "_sym_age", "_bar_idx", "_rebal_bucket"])
    )


def attach_forward_labels(
    df: pl.DataFrame,
    horizons: list[int] | tuple[int, ...] = (1, 2, 4, 8, 16, 32),
) -> pl.DataFrame:
    """Attach strictly executable open-to-open forward return labels: open(t+1+h)/open(t+1) - 1."""
    df = df.sort(["symbol", "timestamp"])
    next_open = pl.col("open").shift(-1).over("symbol")
    exprs = [
        (pl.col("open").shift(-(1 + h)).over("symbol") / next_open - 1.0).alias(f"fwd_ret_{h}")
        for h in horizons
    ]
    # Also store single-bar executable return open(t+2)/open(t+1) - 1 for portfolio step PnL
    if 1 not in horizons:
        exprs.append((pl.col("open").shift(-2).over("symbol") / next_open - 1.0).alias("fwd_ret_1"))
    return df.with_columns(exprs)


def build_panel_from_raw(
    raw_dir: str | Path,
    cfg: dict[str, Any],
    output_path: str | Path | None = None,
) -> pl.DataFrame:
    """Assemble clean multi-asset panel Parquet from downloaded Binance raw archives."""
    raw_root = Path(raw_dir)
    kline_files = sorted((raw_root / "klines").glob("*/*.parquet"))
    if not kline_files:
        raise FileNotFoundError(f"No kline parquet files found under {raw_root / 'klines'}")

    klines = (
        pl.scan_parquet(kline_files)
        .unique(subset=["symbol", "timestamp"], keep="last")
        .sort(["symbol", "timestamp"])
        .collect()
    )

    # Merge funding rates using strictly backward join_asof
    funding_files = sorted((raw_root / "funding").glob("*/*.parquet"))
    if funding_files:
        funding = (
            pl.scan_parquet(funding_files)
            .unique(subset=["symbol", "timestamp"], keep="last")
            .sort(["symbol", "timestamp"])
            .collect()
            .with_columns(pl.col("timestamp").alias("_funding_ts"))
        )
        klines = klines.join_asof(
            funding,
            on="timestamp",
            by="symbol",
            strategy="backward",
        ).with_columns(
            pl.col("funding_rate").fill_null(0.0),
            # Exact indicator for bars where funding is settled (within 1 bar of funding_ts)
            (pl.col("timestamp") == pl.col("_funding_ts")).fill_null(False).alias("is_funding_bar"),
        ).drop("_funding_ts")
    else:
        klines = klines.with_columns(
            pl.lit(0.0).alias("funding_rate"),
            pl.lit(False).alias("is_funding_bar"),
        )

    # Merge optional OI metrics using strictly backward join_asof
    metrics_files = sorted((raw_root / "metrics").glob("*/*.parquet"))
    if metrics_files:
        metrics = (
            pl.scan_parquet(metrics_files)
            .unique(subset=["symbol", "timestamp"], keep="last")
            .sort(["symbol", "timestamp"])
            .collect()
        )
        klines = klines.join_asof(
            metrics,
            on="timestamp",
            by="symbol",
            strategy="backward",
        )
        if "oi" not in klines.columns:
            klines = klines.with_columns(pl.col("quote_vol").alias("oi"))
        else:
            klines = klines.with_columns(pl.col("oi").fill_null(strategy="forward").over("symbol").fill_null(0.0))
    else:
        # Clean fallback proxy when daily metrics were not downloaded
        klines = klines.with_columns(pl.col("quote_vol").alias("oi"))

    # Add causal BTC market benchmark return for beta/residual factors
    btc_ret = (
        klines.filter(pl.col("symbol") == "BTCUSDT")
        .sort("timestamp")
        .select(
            "timestamp",
            (pl.col("close") / pl.col("close").shift(1) - 1.0).fill_null(0.0).alias("mkt_ret"),
        )
    )
    if btc_ret.height > 0:
        klines = klines.join(btc_ret, on="timestamp", how="left").with_columns(
            pl.col("mkt_ret").fill_null(0.0)
        )
    else:
        klines = klines.with_columns(pl.lit(0.0).alias("mkt_ret"))

    u_cfg = cfg.get("universe", {})
    m_cfg = cfg.get("market", {})
    e_cfg = cfg.get("evaluation", {})

    panel = build_point_in_time_universe(
        klines,
        top_n=int(u_cfg.get("top_n", 60)),
        liquidity_lookback_bars=int(u_cfg.get("liquidity_lookback_bars", 2880)),
        rebalance_bars=int(u_cfg.get("rebalance_bars", 672)),
        min_history_bars=int(u_cfg.get("min_history_bars", 480)),
        min_daily_quote_vol=float(u_cfg.get("min_daily_quote_vol", 5_000_000.0)),
        bars_per_day=int(m_cfg.get("bars_per_day", 96)),
    )
    panel = attach_forward_labels(panel, horizons=e_cfg.get("decay_horizons", [1, 2, 4, 8, 16, 32]))

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        panel.write_parquet(out)

    return panel


def split_panel(panel: pl.DataFrame, splits_cfg: dict[str, str]) -> dict[str, pl.DataFrame]:
    """Slice panel strictly into non-overlapping Train / Val / Holdout Test splits."""
    def _parse(s: str) -> dt.datetime:
        return dt.datetime.fromisoformat(s)

    t0, t1 = _parse(splits_cfg["train_start"]), _parse(splits_cfg["train_end"]) + dt.timedelta(days=1)
    v0, v1 = _parse(splits_cfg["val_start"]), _parse(splits_cfg["val_end"]) + dt.timedelta(days=1)
    h0, h1 = _parse(splits_cfg["holdout_start"]), _parse(splits_cfg["holdout_end"]) + dt.timedelta(days=1)

    return {
        "train": panel.filter((pl.col("timestamp") >= t0) & (pl.col("timestamp") < t1)),
        "val": panel.filter((pl.col("timestamp") >= v0) & (pl.col("timestamp") < v1)),
        "holdout": panel.filter((pl.col("timestamp") >= h0) & (pl.col("timestamp") < h1)),
    }


def make_synthetic_panel(
    n_symbols: int = 30,
    n_bars: int = 1200,
    seed: int = 42,
    start: dt.datetime = dt.datetime(2024, 1, 1, 0, 0),
    bar_minutes: int = 15,
    horizons: tuple[int, ...] = (1, 2, 4, 8, 16),
) -> pl.DataFrame:
    """Generate a realistic multi-asset 15m futures panel for tests, benchmarks, and dry runs.

    Includes:
    - Common BTC market factor + heterogeneous asset betas
    - Genuine weak microstructure signal (order-flow imbalance + short-horizon mean reversion
      + funding-rate crowding) with realistic low SNR so IC/ICIR behave like real markets
    - Strictly causal Point-in-Time universe mask and open-to-open forward return labels.
    """
    rng = np.random.default_rng(seed)
    timestamps = [start + dt.timedelta(minutes=bar_minutes * i) for i in range(n_bars)]

    # Common market shock (BTCUSDT) with volatility clustering
    mkt_vol = np.full(n_bars, 0.004)
    mkt_ret = np.zeros(n_bars)
    for t in range(1, n_bars):
        mkt_vol[t] = 0.85 * mkt_vol[t - 1] + 0.15 * (0.003 + 0.6 * abs(mkt_ret[t - 1]))
        mkt_ret[t] = rng.normal(0.0, mkt_vol[t])

    symbols = ["BTCUSDT", "ETHUSDT"] + [f"ALT{i:02d}USDT" for i in range(1, max(1, n_symbols - 1))]
    symbols = symbols[:n_symbols]

    # Pre-generate cross-sectional latent microstructure state so alphas are cross-sectionally informative
    ofi_state = rng.normal(0.0, 1.0, size=(n_bars, n_symbols))
    funding_state = np.zeros((n_bars, n_symbols))
    for t in range(1, n_bars):
        ofi_state[t] = 0.35 * ofi_state[t - 1] + np.sqrt(1 - 0.35**2) * rng.normal(0.0, 1.0, size=n_symbols)
        funding_state[t] = 0.92 * funding_state[t - 1] + 0.00015 * rng.normal(0.0, 1.0, size=n_symbols)

    # Cross-sectionally demean latent states
    ofi_cs = ofi_state - ofi_state.mean(axis=1, keepdims=True)
    fund_cs = funding_state - funding_state.mean(axis=1, keepdims=True)

    frames: list[pl.DataFrame] = []
    for idx, sym in enumerate(symbols):
        beta = 1.0 if idx == 0 else float(rng.uniform(0.7, 1.6))
        base_price = 40000.0 if idx == 0 else (2500.0 if idx == 1 else float(rng.uniform(0.5, 120.0)))
        base_vol_usd = 8e7 if idx < 2 else float(rng.uniform(1e6, 3e7))

        # Construct realistic next-bar return driven weakly by lagged OFI and negative funding crowding
        idio_noise = rng.normal(0.0, 0.007, size=n_bars)
        lag_ofi = np.roll(ofi_cs[:, idx], 1)
        lag_ofi[0] = 0.0
        lag_fund = np.roll(fund_cs[:, idx], 1)
        lag_fund[0] = 0.0

        # Weak realistic alpha (OOS RankIC roughly ~0.02 - 0.05) + short-term reversal
        ret = np.zeros(n_bars)
        for t in range(1, n_bars):
            ret[t] = (
                beta * mkt_ret[t]
                + 0.0007 * lag_ofi[t]
                - 1.2 * lag_fund[t]
                - 0.04 * (ret[t - 1] - beta * mkt_ret[t - 1])
                + idio_noise[t]
            )

        close = base_price * np.exp(np.cumsum(ret))
        open_p = np.empty(n_bars)
        open_p[0] = base_price
        open_p[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.0002, size=n_bars - 1))

        spread_mag = np.abs(rng.normal(0.003, 0.002, size=n_bars))
        high = np.maximum(open_p, close) * (1.0 + spread_mag)
        low = np.minimum(open_p, close) * (1.0 - spread_mag)

        quote_vol = base_vol_usd / 96.0 * np.exp(rng.normal(0.0, 0.45, size=n_bars) + 15.0 * np.abs(ret))
        volume = quote_vol / np.maximum(close, 1e-8)
        count = np.maximum(10.0, quote_vol / rng.uniform(500.0, 4000.0, size=n_bars))

        # Taker buy ratio correlated with contemporary ofi_state
        tbr = np.clip(0.5 + 0.14 * np.tanh(ofi_state[:, idx]) + rng.normal(0.0, 0.04, size=n_bars), 0.05, 0.95)
        taker_buy_vol = volume * tbr
        taker_buy_quote_vol = quote_vol * tbr

        oi = base_vol_usd * 2.5 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n_bars) + 0.002 * ofi_state[:, idx]))
        is_funding_bar = np.array([(i % 32) == 0 for i in range(n_bars)], dtype=bool)
        funding_rate = np.clip(funding_state[:, idx] + 0.0001, -0.002, 0.003)

        frames.append(
            pl.DataFrame(
                {
                    "symbol": [sym] * n_bars,
                    "timestamp": timestamps,
                    "open": open_p,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "quote_vol": quote_vol,
                    "count": count,
                    "taker_buy_vol": taker_buy_vol,
                    "taker_buy_quote_vol": taker_buy_quote_vol,
                    "funding_rate": funding_rate,
                    "is_funding_bar": is_funding_bar,
                    "oi": oi,
                    "mkt_ret": mkt_ret,
                }
            )
        )

    panel = pl.concat(frames, how="vertical")
    panel = build_point_in_time_universe(
        panel,
        top_n=min(n_symbols, 25),
        liquidity_lookback_bars=96,
        rebalance_bars=48,
        min_history_bars=24,
        min_daily_quote_vol=0.0,
        bars_per_day=96,
    )
    panel = attach_forward_labels(panel, horizons=horizons)
    return panel
