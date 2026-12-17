"""Causal time-series and cross-sectional operators powered by Polars & Numba.

Every operator is strictly causal: at timestamp `t`, output depends ONLY on data
at timestamps `<= t`. All time-series kernels respect symbol boundaries via CSR
group offsets and execute in parallel across symbols using Numba `prange`.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit, prange

EPS = 1e-12


def compute_group_offsets(symbols: np.ndarray) -> np.ndarray:
    """Compute CSR-style start/end indices for contiguous symbol blocks in a sorted panel."""
    n = len(symbols)
    if n == 0:
        return np.array([0], dtype=np.int64)
    if n == 1:
        return np.array([0, 1], dtype=np.int64)
    # Vectorized boundary detection via numpy comparison (orders of magnitude faster than Python loop)
    changes = np.flatnonzero(symbols[1:] != symbols[:-1]) + 1
    out = np.empty(changes.size + 2, dtype=np.int64)
    out[0] = 0
    out[1:-1] = changes
    out[-1] = n
    return out


def compute_group_offsets_df(df: pl.DataFrame) -> np.ndarray:
    """Compute CSR-style symbol boundaries directly inside Polars Rust engine (<1ms on millions of rows)."""
    if df.height == 0:
        return np.array([0], dtype=np.int64)
    counts = (
        df.select(pl.col("symbol").rle_id().alias("_rid"))
        .group_by("_rid", maintain_order=True)
        .len()
        .get_column("len")
        .to_numpy()
    )
    out = np.empty(counts.size + 1, dtype=np.int64)
    out[0] = 0
    np.cumsum(counts, out=out[1:])
    return out


@njit(parallel=True, cache=True)
def numba_ts_rank(values: np.ndarray, offsets: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling percentile rank of x[t] within x[t - window + 1 : t + 1] in [0, 1]."""
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    n_groups = offsets.shape[0] - 1
    min_obs = max(2, window // 2)

    for g in prange(n_groups):
        start = offsets[g]
        end = offsets[g + 1]
        for i in range(start, end):
            cur = values[i]
            if np.isnan(cur):
                continue
            w_start = i - window + 1
            if w_start < start:
                w_start = start
            less = 0
            equal = 0
            valid = 0
            for j in range(w_start, i + 1):
                v = values[j]
                if not np.isnan(v):
                    valid += 1
                    if v < cur:
                        less += 1
                    elif v == cur:
                        equal += 1
            if valid >= min_obs:
                out[i] = (less + 0.5 * (equal - 1)) / max(1, valid - 1) if valid > 1 else 0.5
    return out


@njit(parallel=True, cache=True)
def numba_ts_decay_linear(values: np.ndarray, offsets: np.ndarray, window: int) -> np.ndarray:
    """Causal linearly-weighted moving average with weights 1, 2, ..., window."""
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    n_groups = offsets.shape[0] - 1
    min_obs = max(2, window // 2)

    for g in prange(n_groups):
        start = offsets[g]
        end = offsets[g + 1]
        for i in range(start, end):
            w_start = i - window + 1
            if w_start < start:
                w_start = start
            num = 0.0
            den = 0.0
            valid = 0
            for j in range(w_start, i + 1):
                v = values[j]
                if not np.isnan(v):
                    weight = float(j - w_start + 1)
                    num += weight * v
                    den += weight
                    valid += 1
            if valid >= min_obs and den > 0.0:
                out[i] = num / den
    return out


@njit(parallel=True, cache=True)
def numba_ts_slope(values: np.ndarray, offsets: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling OLS slope of x against local time index [0..k-1]."""
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    n_groups = offsets.shape[0] - 1
    min_obs = max(3, window // 2)

    for g in prange(n_groups):
        start = offsets[g]
        end = offsets[g + 1]
        for i in range(start, end):
            w_start = i - window + 1
            if w_start < start:
                w_start = start
            sx = 0.0
            sy = 0.0
            sxx = 0.0
            sxy = 0.0
            valid = 0
            for j in range(w_start, i + 1):
                v = values[j]
                if not np.isnan(v):
                    t_idx = float(j - w_start)
                    sx += t_idx
                    sy += v
                    sxx += t_idx * t_idx
                    sxy += t_idx * v
                    valid += 1
            if valid >= min_obs:
                denom = valid * sxx - sx * sx
                if denom > 1e-12:
                    out[i] = (valid * sxy - sx * sy) / denom
    return out


@njit(parallel=True, cache=True)
def numba_ts_corr(x: np.ndarray, y: np.ndarray, offsets: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling Pearson correlation between two series within each symbol."""
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    n_groups = offsets.shape[0] - 1
    min_obs = max(3, window // 2)

    for g in prange(n_groups):
        start = offsets[g]
        end = offsets[g + 1]
        for i in range(start, end):
            w_start = i - window + 1
            if w_start < start:
                w_start = start
            sx = 0.0
            sy = 0.0
            sxx = 0.0
            syy = 0.0
            sxy = 0.0
            valid = 0
            for j in range(w_start, i + 1):
                vx = x[j]
                vy = y[j]
                if not np.isnan(vx) and not np.isnan(vy):
                    sx += vx
                    sy += vy
                    sxx += vx * vx
                    syy += vy * vy
                    sxy += vx * vy
                    valid += 1
            if valid >= min_obs:
                vx_num = valid * sxx - sx * sx
                vy_num = valid * syy - sy * sy
                if vx_num > 1e-18 and vy_num > 1e-18:
                    out[i] = (valid * sxy - sx * sy) / np.sqrt(vx_num * vy_num)
    return out


@njit(parallel=True, cache=True)
def numba_ts_beta_resid(
    y: np.ndarray,
    x: np.ndarray,
    offsets: np.ndarray,
    window: int,
) -> np.ndarray:
    """Causal rolling OLS residual: y[t] - (alpha_t + beta_t * x[t]) estimated over [t-w+1 : t+1]."""
    n = y.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    n_groups = offsets.shape[0] - 1
    min_obs = max(5, window // 2)

    for g in prange(n_groups):
        start = offsets[g]
        end = offsets[g + 1]
        for i in range(start, end):
            yi = y[i]
            xi = x[i]
            if np.isnan(yi) or np.isnan(xi):
                continue
            w_start = i - window + 1
            if w_start < start:
                w_start = start
            sx = 0.0
            sy = 0.0
            sxx = 0.0
            sxy = 0.0
            valid = 0
            for j in range(w_start, i + 1):
                vx = x[j]
                vy = y[j]
                if not np.isnan(vx) and not np.isnan(vy):
                    sx += vx
                    sy += vy
                    sxx += vx * vx
                    sxy += vx * vy
                    valid += 1
            if valid >= min_obs:
                denom = valid * sxx - sx * sx
                if denom > 1e-18:
                    beta = (valid * sxy - sx * sy) / denom
                    alpha = (sy - beta * sx) / valid
                    out[i] = yi - (alpha + beta * xi)
    return out


# ---------------------------------------------------------------------------
# Pure Polars causal expressions (vectorized over symbol / timestamp)
# ---------------------------------------------------------------------------

def _min_samples(w: int) -> int:
    return max(2, w // 2)


def pl_ts_mean(expr: pl.Expr, w: int) -> pl.Expr:
    return expr.rolling_mean(window_size=w, min_samples=_min_samples(w)).over("symbol")


def pl_ts_std(expr: pl.Expr, w: int) -> pl.Expr:
    return expr.rolling_std(window_size=w, min_samples=_min_samples(w)).over("symbol")


def pl_ts_sum(expr: pl.Expr, w: int) -> pl.Expr:
    return expr.rolling_sum(window_size=w, min_samples=_min_samples(w)).over("symbol")


def pl_ts_min(expr: pl.Expr, w: int) -> pl.Expr:
    return expr.rolling_min(window_size=w, min_samples=_min_samples(w)).over("symbol")


def pl_ts_max(expr: pl.Expr, w: int) -> pl.Expr:
    return expr.rolling_max(window_size=w, min_samples=_min_samples(w)).over("symbol")


def pl_ts_skew(expr: pl.Expr, w: int) -> pl.Expr:
    return expr.rolling_skew(window_size=w).over("symbol")


def pl_ts_delta(expr: pl.Expr, w: int) -> pl.Expr:
    return (expr - expr.shift(w)).over("symbol")


def pl_ts_delay(expr: pl.Expr, w: int) -> pl.Expr:
    return expr.shift(w).over("symbol")


def pl_ewm_mean(expr: pl.Expr, w: int) -> pl.Expr:
    return expr.ewm_mean(span=w, adjust=False, min_samples=_min_samples(w)).over("symbol")


def _mask_universe(expr: pl.Expr, use_universe_mask: bool) -> pl.Expr:
    if use_universe_mask:
        return pl.when(pl.col("in_universe")).then(expr).otherwise(None)
    return expr


def pl_cs_rank(expr: pl.Expr, use_universe_mask: bool = True) -> pl.Expr:
    masked = _mask_universe(expr, use_universe_mask)
    r = masked.rank(method="average").over("timestamp")
    cnt = masked.count().over("timestamp")
    return pl.when(cnt > 1).then((r - 1.0) / (cnt - 1.0) - 0.5).otherwise(None)


def pl_cs_demean(expr: pl.Expr, use_universe_mask: bool = True) -> pl.Expr:
    masked = _mask_universe(expr, use_universe_mask)
    return masked - masked.mean().over("timestamp")


def pl_cs_zscore(expr: pl.Expr, use_universe_mask: bool = True) -> pl.Expr:
    masked = _mask_universe(expr, use_universe_mask)
    mu = masked.mean().over("timestamp")
    sd = masked.std().over("timestamp")
    return pl.when(sd > EPS).then((masked - mu) / sd).otherwise(0.0).clip(-5.0, 5.0)


def pl_cs_neutralize(y: pl.Expr, x: pl.Expr, use_universe_mask: bool = True) -> pl.Expr:
    """Cross-sectional OLS neutralization: residual of y regressed on x at each timestamp."""
    ym = _mask_universe(y, use_universe_mask)
    xm = _mask_universe(x, use_universe_mask)
    valid = ym.is_not_null() & xm.is_not_null() & ym.is_finite() & xm.is_finite()
    yv = pl.when(valid).then(ym).otherwise(None)
    xv = pl.when(valid).then(xm).otherwise(None)
    dy = yv - yv.mean().over("timestamp")
    dx = xv - xv.mean().over("timestamp")
    cov = (dx * dy).mean().over("timestamp")
    var = (dx * dx).mean().over("timestamp")
    beta = pl.when(var > EPS).then(cov / var).otherwise(0.0)
    return dy - beta * dx


def pl_log1p(expr: pl.Expr) -> pl.Expr:
    return expr.clip(lower_bound=0.0).log1p()


def pl_signed_power(expr: pl.Expr, p: float) -> pl.Expr:
    return expr.sign() * (expr.abs().clip(lower_bound=EPS).pow(p))


def pl_safe_div(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den.abs() > EPS).then(num / den).otherwise(None)
