"""Vectorized market-neutral portfolio backtester with realistic perp execution & costs.

Design guarantees:
1. Signal generated at bar `t` close earns strictly next-bar open-to-open return `fwd_ret_1[t]`.
2. Dollar-neutral portfolio (`sum(w) == 0`, `sum(|w|) == 1.0`) with single-name weight cap
   and optional causal inverse-volatility weighting.
3. Exponential turnover smoothing / deadband buffer (`w_t = (1-alpha)*w_{t-1} + alpha*w_target`)
   to quantify real post-cost alpha vs transaction fee drag.
4. Explicit perpetual funding-rate settlement PnL (`-w * funding_rate` on funding timestamps).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import polars as pl


@dataclass
class BacktestConfig:
    fee_bps: float = 2.5
    turnover_ema_alpha: float = 0.30
    rebalance_every: int = 1
    top_frac: float = 0.50          # 0.50 = full cross-section; e.g. 0.20 = Long top 20% / Short bottom 20%
    deadband: float = 0.0
    max_single_weight: float = 0.05
    use_inv_vol: bool = True
    vol_window: int = 192
    include_funding_pnl: bool = True
    bars_per_day: int = 96
    bars_per_year: int = 35040


@dataclass
class BacktestResult:
    fee_bps: float
    turnover_ema_alpha: float
    n_bars: int
    ann_return: float
    ann_vol: float
    sharpe: float
    calmar: float
    max_drawdown: float
    win_rate: float
    avg_daily_turnover: float
    total_gross_return: float
    total_fee_drag: float
    total_funding_pnl: float
    total_net_return: float
    regime_sharpe: dict[str, float] = field(default_factory=dict)

    def to_summary_dict(self) -> dict:
        return asdict(self)


def _panel_to_matrices(
    df: pl.DataFrame,
    signal_col: str,
    vol_window: int,
) -> dict[str, np.ndarray]:
    """Pivot sorted panel into dense (T, N) float64 matrices for fast exact simulation."""
    work = df.sort(["symbol", "timestamp"]).with_columns(
        (pl.col("close") / pl.col("close").shift(1) - 1.0).over("symbol").alias("_bar_ret")
    ).with_columns(
        pl.col("_bar_ret")
        .rolling_std(window_size=vol_window, min_samples=max(8, vol_window // 4))
        .over("symbol")
        .alias("_roll_vol")
    )

    timestamps = work.select("timestamp").unique().sort("timestamp")
    symbols = work.select("symbol").unique().sort("symbol")
    ts_list = timestamps.get_column("timestamp").to_list()
    sym_list = symbols.get_column("symbol").to_list()
    n_t = len(ts_list)
    n_s = len(sym_list)

    ts_idx = timestamps.with_row_index("__bt_ti")
    sym_idx = symbols.with_row_index("__bt_si")
    drop_existing = [c for c in ("__bt_ti", "__bt_si") if c in work.columns]
    if drop_existing:
        work = work.drop(drop_existing)
    indexed = work.join(ts_idx, on="timestamp", how="inner").join(sym_idx, on="symbol", how="inner")

    ti = indexed.get_column("__bt_ti").to_numpy()
    si = indexed.get_column("__bt_si").to_numpy()

    def _fill(col: str, default: float = np.nan) -> np.ndarray:
        arr = np.full((n_t, n_s), default, dtype=np.float64)
        vals = indexed.get_column(col).cast(pl.Float64).to_numpy()
        arr[ti, si] = vals
        return arr

    in_uni = np.zeros((n_t, n_s), dtype=bool)
    in_uni[ti, si] = indexed.get_column("in_universe").to_numpy().astype(bool)

    is_fund = np.zeros((n_t, n_s), dtype=bool)
    if "is_funding_bar" in indexed.columns:
        is_fund[ti, si] = indexed.get_column("is_funding_bar").to_numpy().astype(bool)

    mkt_ret_1d = np.zeros(n_t, dtype=np.float64)
    if "mkt_ret" in indexed.columns:
        mkt_ts = (
            indexed.group_by("__bt_ti")
            .agg(pl.col("mkt_ret").first().alias("mr"))
            .sort("__bt_ti")
        )
        mkt_ret_1d[mkt_ts.get_column("__bt_ti").to_numpy()] = mkt_ts.get_column("mr").fill_null(0.0).to_numpy()

    return {
        "signal": _fill(signal_col, np.nan),
        "fwd_ret_1": _fill("fwd_ret_1", 0.0),
        "roll_vol": _fill("_roll_vol", np.nan),
        "funding_rate": _fill("funding_rate", 0.0) if "funding_rate" in indexed.columns else np.zeros((n_t, n_s)),
        "in_universe": in_uni,
        "is_funding_bar": is_fund,
        "mkt_ret": mkt_ret_1d,
    }


def _compute_target_weights(
    sig_row: np.ndarray,
    uni_row: np.ndarray,
    vol_row: np.ndarray,
    use_inv_vol: bool,
    max_single_weight: float,
    top_frac: float = 0.50,
) -> np.ndarray:
    n = sig_row.shape[0]
    w = np.zeros(n, dtype=np.float64)
    valid = uni_row & np.isfinite(sig_row)
    k = int(np.sum(valid))
    if k < 4:
        return w

    # Cross-sectional rank centered in [-0.5, +0.5]
    vals = sig_row[valid]
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(k, dtype=np.float64)
    ranks[order] = np.linspace(-0.5, 0.5, k)

    if top_frac < 0.499:
        # Concentrated Long Top-q / Short Bottom-q portfolio (zero weight in noisy middle)
        q_cnt = max(2, int(round(k * top_frac)))
        raw = np.zeros(k, dtype=np.float64)
        raw[order[-q_cnt:]] = 1.0
        raw[order[:q_cnt]] = -1.0
    else:
        raw = ranks

    if use_inv_vol:
        v = vol_row[valid]
        med_v = float(np.nanmedian(v)) if np.any(np.isfinite(v)) else 0.01
        v_clean = np.where(np.isfinite(v) & (v > 1e-6), v, max(med_v, 1e-4))
        inv_v = 1.0 / v_clean
        raw = raw * inv_v

    # Enforce strict dollar neutrality and gross exposure = 1.0 with iterative weight capping
    active_sel = raw != 0.0
    if np.sum(active_sel) < 2:
        return w
    raw[active_sel] = raw[active_sel] - np.mean(raw[active_sel])
    gross = float(np.sum(np.abs(raw)))
    if gross <= 1e-12:
        return w
    wt = raw / gross

    if max_single_weight > 0:
        for _ in range(5):
            wt = np.clip(wt, -max_single_weight, max_single_weight)
            nz = wt != 0.0
            if np.sum(nz) < 2:
                return np.zeros(n, dtype=np.float64)
            wt[nz] = wt[nz] - np.mean(wt[nz])
            g = float(np.sum(np.abs(wt)))
            if g <= 1e-12:
                return np.zeros(n, dtype=np.float64)
            wt = wt / g
            if np.max(np.abs(wt)) <= max_single_weight + 1e-6:
                break

    w[valid] = wt
    return w


def run_backtest(
    df: pl.DataFrame,
    signal_col: str,
    config: BacktestConfig | None = None,
) -> tuple[BacktestResult, dict[str, np.ndarray]]:
    """Run exact vectorized market-neutral backtest and return metrics + equity series."""
    cfg = config or BacktestConfig()
    mats = _panel_to_matrices(df, signal_col=signal_col, vol_window=cfg.vol_window)
    sig = mats["signal"]
    fwd1 = np.where(np.isfinite(mats["fwd_ret_1"]), mats["fwd_ret_1"], 0.0)
    roll_vol = mats["roll_vol"]
    uni = mats["in_universe"]
    fund = np.where(np.isfinite(mats["funding_rate"]), mats["funding_rate"], 0.0)
    is_fund = mats["is_funding_bar"]
    mkt_ret = mats["mkt_ret"]

    n_t, n_s = sig.shape
    w_prev = np.zeros(n_s, dtype=np.float64)

    gross_rets = np.zeros(n_t, dtype=np.float64)
    fee_costs = np.zeros(n_t, dtype=np.float64)
    fund_pnls = np.zeros(n_t, dtype=np.float64)
    net_rets = np.zeros(n_t, dtype=np.float64)
    turnovers = np.zeros(n_t, dtype=np.float64)

    fee_rate = cfg.fee_bps / 10_000.0
    alpha = float(np.clip(cfg.turnover_ema_alpha, 0.01, 1.0))
    rebal_every = max(1, int(cfg.rebalance_every))

    for t in range(n_t):
        is_rebal = (t % rebal_every) == 0
        if is_rebal:
            w_target = _compute_target_weights(
                sig[t],
                uni[t],
                roll_vol[t],
                use_inv_vol=cfg.use_inv_vol,
                max_single_weight=cfg.max_single_weight,
                top_frac=cfg.top_frac,
            )

            # Apply turnover smoothing & optional deadband
            if np.any(w_target != 0.0):
                w_cand = (1.0 - alpha) * w_prev + alpha * w_target
                if cfg.deadband > 0.0:
                    delta = w_cand - w_prev
                    w_cand = np.where(np.abs(delta) < cfg.deadband, w_prev, w_cand)
                # Re-normalize strictly to dollar neutral & gross == 1.0
                active = w_cand != 0.0
                if np.sum(active) >= 2:
                    w_cand[active] -= np.mean(w_cand[active])
                    g = float(np.sum(np.abs(w_cand)))
                    if g > 1e-12:
                        w_cand /= g
                w_new = w_cand
            else:
                w_new = np.zeros(n_s, dtype=np.float64)
        else:
            # Hold drifted portfolio between scheduled rebalances (zero artificial churn)
            w_new = w_prev

        to = float(np.sum(np.abs(w_new - w_prev)))
        fee = to * fee_rate
        g_ret = float(np.dot(w_new, fwd1[t]))
        f_pnl = float(-np.dot(w_new, fund[t] * is_fund[t])) if cfg.include_funding_pnl else 0.0

        gross_rets[t] = g_ret
        fee_costs[t] = fee
        fund_pnls[t] = f_pnl
        net_rets[t] = g_ret - fee + f_pnl
        turnovers[t] = to

        # Drift weights by realized next-bar asset returns before next rebalance
        drifted = w_new * (1.0 + fwd1[t])
        d_gross = float(np.sum(np.abs(drifted)))
        w_prev = drifted / d_gross if d_gross > 1e-12 else np.zeros(n_s, dtype=np.float64)

    # Metrics over active bars (where portfolio had exposure)
    active_mask = (turnovers > 0) | (gross_rets != 0)
    r = net_rets[active_mask] if np.any(active_mask) else net_rets
    n_active = int(r.shape[0])

    cum_log = np.cumsum(np.log1p(np.clip(net_rets, -0.95, 5.0)))
    equity = np.exp(cum_log)
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / np.maximum(running_max, 1e-12) - 1.0
    max_dd = float(np.min(drawdown)) if drawdown.size > 0 else 0.0

    mean_bar = float(np.mean(r)) if n_active > 0 else 0.0
    std_bar = float(np.std(r, ddof=1)) if n_active > 1 else 0.0
    ann_ret = mean_bar * cfg.bars_per_year
    ann_vol = std_bar * np.sqrt(cfg.bars_per_year)
    sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0
    calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0
    win_rate = float(np.mean(r > 0.0)) if n_active > 0 else 0.0
    avg_daily_to = float(np.mean(turnovers[active_mask]) * cfg.bars_per_day) if n_active > 0 else 0.0

    # Market regime attribution using strictly trailing 7-day BTC cumulative return
    regime_sharpe: dict[str, float] = {}
    win_7d = min(cfg.bars_per_day * 7, max(10, n_t // 4))
    if n_t > win_7d:
        csum = np.concatenate([[0.0], np.cumsum(mkt_ret)])
        trail_7d = np.zeros(n_t, dtype=np.float64)
        trail_7d[win_7d:] = csum[win_7d:n_t] - csum[: n_t - win_7d]
        regimes = {
            "bull": (trail_7d > 0.03) & active_mask,
            "bear": (trail_7d < -0.03) & active_mask,
            "sideways": (np.abs(trail_7d) <= 0.03) & active_mask,
        }
        for reg_name, mask in regimes.items():
            sub_r = net_rets[mask]
            if sub_r.size >= 20 and np.std(sub_r, ddof=1) > 1e-12:
                regime_sharpe[reg_name] = float(
                    np.mean(sub_r) / np.std(sub_r, ddof=1) * np.sqrt(cfg.bars_per_year)
                )
            else:
                regime_sharpe[reg_name] = 0.0

    result = BacktestResult(
        fee_bps=cfg.fee_bps,
        turnover_ema_alpha=alpha,
        n_bars=n_active,
        ann_return=float(ann_ret),
        ann_vol=float(ann_vol),
        sharpe=sharpe,
        calmar=calmar,
        max_drawdown=max_dd,
        win_rate=win_rate,
        avg_daily_turnover=avg_daily_to,
        total_gross_return=float(np.sum(gross_rets)),
        total_fee_drag=float(np.sum(fee_costs)),
        total_funding_pnl=float(np.sum(fund_pnls)),
        total_net_return=float(equity[-1] - 1.0) if equity.size > 0 else 0.0,
        regime_sharpe=regime_sharpe,
    )

    series = {
        "gross_rets": gross_rets,
        "fee_costs": fee_costs,
        "fund_pnls": fund_pnls,
        "net_rets": net_rets,
        "equity": equity,
        "drawdown": drawdown,
        "turnovers": turnovers,
    }
    return result, series


def run_fee_and_turnover_sweep(
    df: pl.DataFrame,
    signal_col: str,
    fee_bps_grid: tuple[float, ...] = (0.0, 1.0, 2.5, 5.0),
    alpha_grid: tuple[float, ...] = (1.0, 0.5, 0.3, 0.15),
    base_cfg: BacktestConfig | None = None,
) -> list[BacktestResult]:
    """Grid sweep over fee tiers and turnover smoothing alphas."""
    base = base_cfg or BacktestConfig()
    results: list[BacktestResult] = []
    for alpha in alpha_grid:
        for fee in fee_bps_grid:
            cfg = BacktestConfig(
                fee_bps=fee,
                turnover_ema_alpha=alpha,
                rebalance_every=base.rebalance_every,
                top_frac=base.top_frac,
                deadband=base.deadband,
                max_single_weight=base.max_single_weight,
                use_inv_vol=base.use_inv_vol,
                vol_window=base.vol_window,
                include_funding_pnl=base.include_funding_pnl,
                bars_per_day=base.bars_per_day,
                bars_per_year=base.bars_per_year,
            )
            res, _ = run_backtest(df, signal_col, config=cfg)
            results.append(res)
    return results
