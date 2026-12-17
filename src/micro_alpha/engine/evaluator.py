"""Leak-free quantitative factor evaluation engine.

Computes cross-sectional Spearman RankIC, ICIR, Newey-West HAC t-stat (essential
for overlapping multi-bar horizons), multi-horizon IC decay & half-life, quantile
monotonicity, factor autocorrelation/turnover, and Zoo orthogonality correlations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
import polars as pl


@dataclass
class FactorEvalReport:
    factor_name: str
    horizon: int
    n_timestamps: int
    coverage: float
    mean_rank_ic: float
    ic_std: float
    icir: float
    ann_icir: float
    nw_tstat: float
    ic_pos_ratio: float
    ls_spread: float
    monotonicity: float
    factor_autocorr: float
    implied_turnover: float
    half_life_bars: float | None
    ic_decay: dict[int, float] = field(default_factory=dict)
    quantile_returns: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def newey_west_tstat(series: np.ndarray, lags: int = 8) -> float:
    """Compute Newey-West HAC-adjusted t-statistic for H0: E[series] == 0.

    Uses Bartlett kernel weights w(l) = 1 - l / (lags + 1).
    """
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.shape[0]
    if n < 5:
        return 0.0
    mean = float(np.mean(x))
    xc = x - mean
    gamma0 = float(np.dot(xc, xc) / n)
    max_lag = min(int(lags), n - 1)
    lrv = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_l = float(np.dot(xc[lag:], xc[:-lag]) / n)
        lrv += 2.0 * weight * gamma_l
    if lrv <= 1e-18:
        return 0.0
    se = np.sqrt(lrv / n)
    return float(mean / se)


def compute_rank_ic_series(
    df: pl.DataFrame,
    factor_col: str,
    label_col: str,
    min_assets: int = 6,
) -> pl.DataFrame:
    """Compute per-timestamp cross-sectional Spearman RankIC strictly inside `in_universe`."""
    sub = df.filter(
        pl.col("in_universe")
        & pl.col(factor_col).is_not_null()
        & pl.col(factor_col).is_finite()
        & pl.col(label_col).is_not_null()
        & pl.col(label_col).is_finite()
    ).select(["timestamp", factor_col, label_col])

    if sub.height == 0:
        return pl.DataFrame({"timestamp": [], "rank_ic": [], "n_assets": []})

    ic_df = (
        sub.with_columns(
            pl.col(factor_col).rank(method="average").over("timestamp").alias("_rf"),
            pl.col(label_col).rank(method="average").over("timestamp").alias("_ry"),
        )
        .group_by("timestamp")
        .agg(
            pl.corr("_rf", "_ry").alias("rank_ic"),
            pl.len().alias("n_assets"),
        )
        .filter((pl.col("n_assets") >= min_assets) & pl.col("rank_ic").is_finite())
        .sort("timestamp")
    )
    return ic_df


def _estimate_half_life(ic_decay: dict[int, float]) -> float | None:
    if not ic_decay:
        return None
    horizons = sorted(ic_decay.keys())
    peak_h = max(horizons, key=lambda h: abs(ic_decay[h]))
    peak_val = abs(ic_decay[peak_h])
    if peak_val < 1e-6:
        return None
    target = 0.5 * peak_val
    after = [h for h in horizons if h >= peak_h]
    prev_h, prev_v = peak_h, peak_val
    for h in after[1:]:
        v = abs(ic_decay[h])
        if v <= target:
            if abs(prev_v - v) < 1e-12:
                return float(h)
            frac = (prev_v - target) / (prev_v - v)
            return float(prev_h + frac * (h - prev_h))
        prev_h, prev_v = h, v
    return float(horizons[-1])


def _compute_quantile_stats(
    df: pl.DataFrame,
    factor_col: str,
    label_col: str,
    n_quantiles: int = 5,
    min_assets: int = 10,
) -> tuple[dict[int, float], float, float]:
    sub = df.filter(
        pl.col("in_universe")
        & pl.col(factor_col).is_not_null()
        & pl.col(factor_col).is_finite()
        & pl.col(label_col).is_not_null()
        & pl.col(label_col).is_finite()
    ).select(["timestamp", factor_col, label_col])

    if sub.height == 0:
        return {}, 0.0, 0.0

    q_df = (
        sub.with_columns(
            pl.len().over("timestamp").alias("_cnt"),
            pl.col(factor_col).rank(method="ordinal").over("timestamp").alias("_rk"),
        )
        .filter(pl.col("_cnt") >= min_assets)
        .with_columns(
            (((pl.col("_rk") - 1) * n_quantiles) // pl.col("_cnt") + 1)
            .clip(1, n_quantiles)
            .cast(pl.Int32)
            .alias("_q")
        )
        .group_by(["timestamp", "_q"])
        .agg(pl.col(label_col).mean().alias("_q_ret"))
        .group_by("_q")
        .agg(pl.col("_q_ret").mean().alias("mean_ret"))
        .sort("_q")
    )

    if q_df.height < 2:
        return {}, 0.0, 0.0

    q_map = {int(r["_q"]): float(r["mean_ret"]) for r in q_df.iter_rows(named=True)}
    ls_spread = q_map.get(n_quantiles, 0.0) - q_map.get(1, 0.0)
    qs = np.array(sorted(q_map.keys()), dtype=np.float64)
    rets = np.array([q_map[int(q)] for q in qs], dtype=np.float64)
    # Spearman monotonicity across quantile buckets
    rk_q = np.argsort(np.argsort(qs)).astype(np.float64)
    rk_r = np.argsort(np.argsort(rets)).astype(np.float64)
    if np.std(rk_r) > 1e-12:
        mono = float(np.corrcoef(rk_q, rk_r)[0, 1])
    else:
        mono = 0.0
    return q_map, float(ls_spread), mono


def _compute_factor_autocorr(df: pl.DataFrame, factor_col: str, min_assets: int = 6) -> float:
    sub = (
        df.sort(["symbol", "timestamp"])
        .with_columns(
            pl.when(pl.col("in_universe") & pl.col(factor_col).is_finite())
            .then(pl.col(factor_col))
            .otherwise(None)
            .alias("_f")
        )
        .with_columns(pl.col("_f").shift(1).over("symbol").alias("_f_prev"))
        .filter(pl.col("_f").is_not_null() & pl.col("_f_prev").is_not_null())
        .with_columns(
            pl.col("_f").rank(method="average").over("timestamp").alias("_r0"),
            pl.col("_f_prev").rank(method="average").over("timestamp").alias("_r1"),
        )
        .group_by("timestamp")
        .agg(pl.corr("_r0", "_r1").alias("ac"), pl.len().alias("n"))
        .filter((pl.col("n") >= min_assets) & pl.col("ac").is_finite())
    )
    if sub.height == 0:
        return 0.0
    return float(sub.get_column("ac").mean())


def evaluate_factor(
    df: pl.DataFrame,
    factor_col: str,
    primary_horizon: int = 4,
    decay_horizons: Sequence[int] = (1, 2, 4, 8, 16, 32),
    n_quantiles: int = 5,
    nw_lags: int = 8,
    bars_per_year: int = 35040,
) -> FactorEvalReport:
    """Evaluate a single factor column on a panel split (Train / Val / Holdout)."""
    label_col = f"fwd_ret_{primary_horizon}"
    if label_col not in df.columns:
        raise ValueError(f"Missing label column '{label_col}' in panel.")

    uni_df = df.filter(pl.col("in_universe"))
    total_uni = max(1, uni_df.height)
    valid_cnt = uni_df.filter(pl.col(factor_col).is_not_null() & pl.col(factor_col).is_finite()).height
    coverage = float(valid_cnt / total_uni)

    ic_df = compute_rank_ic_series(df, factor_col, label_col)
    if ic_df.height < 5:
        return FactorEvalReport(
            factor_name=factor_col,
            horizon=primary_horizon,
            n_timestamps=ic_df.height,
            coverage=coverage,
            mean_rank_ic=0.0,
            ic_std=0.0,
            icir=0.0,
            ann_icir=0.0,
            nw_tstat=0.0,
            ic_pos_ratio=0.0,
            ls_spread=0.0,
            monotonicity=0.0,
            factor_autocorr=0.0,
            implied_turnover=1.0,
            half_life_bars=None,
        )

    ics = ic_df.get_column("rank_ic").to_numpy()
    mean_ic = float(np.mean(ics))
    std_ic = float(np.std(ics, ddof=1))
    icir = float(mean_ic / std_ic) if std_ic > 1e-12 else 0.0
    # Effective non-overlapping frequency scaling for annualized ICIR
    eff_periods_per_year = bars_per_year / max(1, primary_horizon)
    ann_icir = float(icir * np.sqrt(eff_periods_per_year))
    tstat = newey_west_tstat(ics, lags=max(nw_lags, primary_horizon * 2))
    pos_ratio = float(np.mean(ics > 0.0)) if mean_ic >= 0 else float(np.mean(ics < 0.0))

    ic_decay: dict[int, float] = {}
    for h in decay_horizons:
        h_col = f"fwd_ret_{h}"
        if h_col in df.columns:
            h_ic_df = compute_rank_ic_series(df, factor_col, h_col)
            ic_decay[int(h)] = float(h_ic_df.get_column("rank_ic").mean()) if h_ic_df.height > 0 else 0.0
    half_life = _estimate_half_life(ic_decay)

    q_map, ls_spread, mono = _compute_quantile_stats(df, factor_col, label_col, n_quantiles=n_quantiles)
    autocorr = _compute_factor_autocorr(df, factor_col)
    implied_turnover = float(np.clip(1.0 - autocorr, 0.0, 2.0))

    return FactorEvalReport(
        factor_name=factor_col,
        horizon=primary_horizon,
        n_timestamps=ic_df.height,
        coverage=coverage,
        mean_rank_ic=mean_ic,
        ic_std=std_ic,
        icir=icir,
        ann_icir=ann_icir,
        nw_tstat=tstat,
        ic_pos_ratio=pos_ratio,
        ls_spread=ls_spread,
        monotonicity=mono,
        factor_autocorr=autocorr,
        implied_turnover=implied_turnover,
        half_life_bars=half_life,
        ic_decay=ic_decay,
        quantile_returns=q_map,
    )


def compute_max_zoo_correlation(
    df: pl.DataFrame,
    candidate_col: str,
    zoo_cols: Sequence[str],
    min_assets: int = 6,
) -> tuple[float, str | None]:
    """Compute max absolute cross-sectional Spearman correlation vs existing Zoo factors.

    IMPORTANT: Call strictly on the Train split to prevent validation/test leakage.
    """
    if not zoo_cols:
        return 0.0, None

    valid_zoo = [c for c in zoo_cols if c in df.columns and c != candidate_col]
    if not valid_zoo:
        return 0.0, None

    uni = df.filter(pl.col("in_universe")).select(["timestamp", candidate_col, *valid_zoo])
    rank_exprs = [
        pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).rank(method="average").over("timestamp").alias(f"_r_{c}")
        for c in [candidate_col, *valid_zoo]
    ]
    ranked = uni.with_columns(rank_exprs)

    cand_r = f"_r_{candidate_col}"
    agg_exprs = [pl.corr(cand_r, f"_r_{c}").alias(c) for c in valid_zoo]
    per_ts = ranked.group_by("timestamp").agg([pl.len().alias("_n"), *agg_exprs]).filter(pl.col("_n") >= min_assets)

    if per_ts.height == 0:
        return 0.0, None

    max_corr = 0.0
    most_corr_col: str | None = None
    for c in valid_zoo:
        vals = per_ts.get_column(c).drop_nulls().to_numpy()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        mean_abs = abs(float(np.mean(vals)))
        if mean_abs > max_corr:
            max_corr = mean_abs
            most_corr_col = c

    return max_corr, most_corr_col


def compute_pairwise_corr_matrix(
    df: pl.DataFrame,
    factor_cols: Sequence[str],
    min_assets: int = 6,
) -> tuple[np.ndarray, float]:
    """Compute average pairwise |RankCorr| matrix across factor_cols and mean off-diagonal |corr|."""
    k = len(factor_cols)
    if k == 0:
        return np.zeros((0, 0)), 0.0
    if k == 1:
        return np.ones((1, 1)), 0.0

    uni = df.filter(pl.col("in_universe")).select(["timestamp", *factor_cols])
    ranked = uni.with_columns(
        [
            pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).rank(method="average").over("timestamp").alias(c)
            for c in factor_cols
        ]
    )

    mat = np.eye(k, dtype=np.float64)
    for i in range(k):
        ci = factor_cols[i]
        aggs = [pl.corr(ci, factor_cols[j]).alias(factor_cols[j]) for j in range(i + 1, k)]
        per_ts = ranked.group_by("timestamp").agg([pl.len().alias("_n"), *aggs]).filter(pl.col("_n") >= min_assets)
        for j in range(i + 1, k):
            cj = factor_cols[j]
            vals = per_ts.get_column(cj).drop_nulls().to_numpy()
            vals = vals[np.isfinite(vals)]
            c_val = float(np.mean(vals)) if vals.size > 0 else 0.0
            mat[i, j] = mat[j, i] = c_val

    off_diag = np.abs(mat[np.triu_indices(k, k=1)])
    mean_off = float(np.mean(off_diag)) if off_diag.size > 0 else 0.0
    return mat, mean_off
