"""Safe AST-to-Polars+Numba DSL compiler for causal alpha expressions.

Never uses Python `eval()` or `exec()`.
Tracks window execution scope (`elem` | `ts` | `cs`) on every AST node so Polars
NEVER nests conflicting `.over("symbol")` and `.over("timestamp")` window clauses
within a single stage. When evaluating a batch of factors, executes independent
expressions cleanly while sharing precomputed symbol offsets.
"""

from __future__ import annotations

import ast
from typing import Sequence

import numpy as np
import polars as pl

from .ast_guard import ASTGuard, ASTGuardConfig, _extract_numeric_literal
from .operators import (
    compute_group_offsets_df,
    numba_ts_beta_resid,
    numba_ts_corr,
    numba_ts_decay_linear,
    numba_ts_rank,
    numba_ts_slope,
    pl_cs_demean,
    pl_cs_neutralize,
    pl_cs_rank,
    pl_cs_zscore,
    pl_ewm_mean,
    pl_log1p,
    pl_safe_div,
    pl_signed_power,
    pl_ts_delay,
    pl_ts_delta,
    pl_ts_max,
    pl_ts_mean,
    pl_ts_min,
    pl_ts_skew,
    pl_ts_std,
    pl_ts_sum,
)

NUMBA_OPS = frozenset({"ts_rank", "ts_decay", "ts_slope", "ts_corr", "ts_beta_resid"})
POLARS_TS_OPS = frozenset(
    {"ts_mean", "ts_std", "ts_sum", "ts_min", "ts_max", "ts_skew", "ts_delta", "ts_delay", "ewm_mean"}
)
POLARS_CS_OPS = frozenset({"cs_rank", "cs_zscore", "cs_demean", "cs_neutralize"})


class _DSLCompiler:
    """Stateful compiler tracking window scopes (`elem` | `ts` | `cs`) to stage Polars `.over()` safely."""

    def __init__(
        self,
        df: pl.DataFrame,
        offsets: np.ndarray,
        use_universe_mask: bool = True,
    ) -> None:
        self.df = df
        self.offsets = offsets
        self.use_universe_mask = use_universe_mask and ("in_universe" in df.columns)
        self._tmp_idx = 0
        self._tmp_cols: list[str] = []

    def _next_tmp(self) -> str:
        name = f"__dsl_tmp_{self._tmp_idx}"
        self._tmp_idx += 1
        self._tmp_cols.append(name)
        return name

    def _materialize_pl(self, expr: pl.Expr) -> pl.Expr:
        """Materialize a Polars expression into a temporary column, resetting window scope to `elem`."""
        col_name = self._next_tmp()
        self.df = self.df.with_columns(
            pl.when(expr.is_finite()).then(expr).otherwise(None).cast(pl.Float64).alias(col_name)
        )
        return pl.col(col_name)

    def _materialize_numpy(self, expr: pl.Expr) -> np.ndarray:
        col_name = self._next_tmp()
        self.df = self.df.with_columns(
            pl.when(expr.is_finite()).then(expr).otherwise(None).cast(pl.Float64).alias(col_name)
        )
        arr = self.df.get_column(col_name).to_numpy(writable=False)
        return np.asarray(arr, dtype=np.float64)

    def _attach_array(self, arr: np.ndarray) -> tuple[pl.Expr, str]:
        col_name = self._next_tmp()
        self.df = self.df.with_columns(pl.Series(name=col_name, values=arr, dtype=pl.Float64))
        return pl.col(col_name), "elem"

    def compile_node(self, node: ast.AST) -> tuple[pl.Expr, str]:
        """Return `(polars_expr, scope)` where scope is `'elem'`, `'ts'`, or `'cs'`."""
        if isinstance(node, ast.Expression):
            return self.compile_node(node.body)

        if isinstance(node, ast.Name):
            return pl.col(node.id).cast(pl.Float64), "elem"

        if isinstance(node, ast.Constant):
            _, val = _extract_numeric_literal(node)
            return pl.lit(float(val)), "elem"

        if isinstance(node, ast.UnaryOp):
            ok_lit, val = _extract_numeric_literal(node)
            if ok_lit and val is not None:
                return pl.lit(float(val)), "elem"
            inner, scope = self.compile_node(node.operand)
            return (-inner if isinstance(node.op, ast.USub) else inner), scope

        if isinstance(node, ast.BinOp):
            left, l_scope = self.compile_node(node.left)
            right, r_scope = self.compile_node(node.right)
            # If two branches belong to incompatible window scopes (e.g. `ts` and `cs`), materialize both
            if l_scope != "elem" and r_scope != "elem" and l_scope != r_scope:
                left = self._materialize_pl(left)
                right = self._materialize_pl(right)
                out_scope = "elem"
            elif l_scope == "ts" and r_scope == "ts":
                # Keep safe by materializing if both carry independent .over("symbol")
                left = self._materialize_pl(left)
                right = self._materialize_pl(right)
                out_scope = "elem"
            elif l_scope == "cs" and r_scope == "cs":
                left = self._materialize_pl(left)
                right = self._materialize_pl(right)
                out_scope = "elem"
            else:
                out_scope = l_scope if l_scope != "elem" else r_scope

            if isinstance(node.op, ast.Add):
                return left + right, out_scope
            if isinstance(node.op, ast.Sub):
                return left - right, out_scope
            if isinstance(node.op, ast.Mult):
                return left * right, out_scope
            if isinstance(node.op, ast.Div):
                return pl_safe_div(left, right), out_scope
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id

            # 1. Numba-accelerated rolling kernels (always materialize child inputs -> returns `elem` column)
            if fn in NUMBA_OPS:
                if fn in ("ts_rank", "ts_decay", "ts_slope"):
                    x_expr, _ = self.compile_node(node.args[0])
                    w = int(_extract_numeric_literal(node.args[1])[1])
                    x_arr = self._materialize_numpy(x_expr)
                    if fn == "ts_rank":
                        res = numba_ts_rank(x_arr, self.offsets, w)
                    elif fn == "ts_decay":
                        res = numba_ts_decay_linear(x_arr, self.offsets, w)
                    else:
                        res = numba_ts_slope(x_arr, self.offsets, w)
                    return self._attach_array(res)

                if fn in ("ts_corr", "ts_beta_resid"):
                    x_expr, _ = self.compile_node(node.args[0])
                    y_expr, _ = self.compile_node(node.args[1])
                    w = int(_extract_numeric_literal(node.args[2])[1])
                    x_arr = self._materialize_numpy(x_expr)
                    y_arr = self._materialize_numpy(y_expr)
                    if fn == "ts_corr":
                        res = numba_ts_corr(x_arr, y_arr, self.offsets, w)
                    else:
                        res = numba_ts_beta_resid(x_arr, y_arr, self.offsets, w)
                    return self._attach_array(res)

            # 2. Pure Polars time-series ops: child MUST have scope == 'elem' before applying .over("symbol")
            if fn in POLARS_TS_OPS:
                child, c_scope = self.compile_node(node.args[0])
                if c_scope != "elem":
                    child = self._materialize_pl(child)
                w = int(_extract_numeric_literal(node.args[1])[1])
                if fn == "ts_mean":
                    return pl_ts_mean(child, w), "ts"
                if fn == "ts_std":
                    return pl_ts_std(child, w), "ts"
                if fn == "ts_sum":
                    return pl_ts_sum(child, w), "ts"
                if fn == "ts_min":
                    return pl_ts_min(child, w), "ts"
                if fn == "ts_max":
                    return pl_ts_max(child, w), "ts"
                if fn == "ts_skew":
                    return pl_ts_skew(child, w), "ts"
                if fn == "ts_delta":
                    return pl_ts_delta(child, w), "ts"
                if fn == "ts_delay":
                    return pl_ts_delay(child, w), "ts"
                if fn == "ewm_mean":
                    return pl_ewm_mean(child, w), "ts"

            # 3. Cross-sectional ops: EVERY child MUST be materialized if scope != 'elem' before .over("timestamp")
            if fn in POLARS_CS_OPS:
                if fn == "cs_neutralize":
                    y_expr, y_scope = self.compile_node(node.args[0])
                    x_expr, x_scope = self.compile_node(node.args[1])
                    if y_scope != "elem":
                        y_expr = self._materialize_pl(y_expr)
                    if x_scope != "elem":
                        x_expr = self._materialize_pl(x_expr)
                    return pl_cs_neutralize(y_expr, x_expr, self.use_universe_mask), "cs"

                child, c_scope = self.compile_node(node.args[0])
                if c_scope != "elem":
                    child = self._materialize_pl(child)
                if fn == "cs_rank":
                    return pl_cs_rank(child, self.use_universe_mask), "cs"
                if fn == "cs_zscore":
                    return pl_cs_zscore(child, self.use_universe_mask), "cs"
                if fn == "cs_demean":
                    return pl_cs_demean(child, self.use_universe_mask), "cs"

            # 4. Element-wise ops preserve child scope
            if fn == "abs":
                c, s = self.compile_node(node.args[0])
                return c.abs(), s
            if fn == "sign":
                c, s = self.compile_node(node.args[0])
                return c.sign(), s
            if fn == "log1p":
                c, s = self.compile_node(node.args[0])
                return pl_log1p(c), s
            if fn == "signed_power":
                c, s = self.compile_node(node.args[0])
                p = float(_extract_numeric_literal(node.args[1])[1])
                return pl_signed_power(c, p), s
            if fn == "clip":
                c, s = self.compile_node(node.args[0])
                lo = float(_extract_numeric_literal(node.args[1])[1])
                hi = float(_extract_numeric_literal(node.args[2])[1])
                return c.clip(lo, hi), s

        raise ValueError(f"Cannot compile AST node: {ast.dump(node)}")


def evaluate_dsl(
    df: pl.DataFrame,
    expr_str: str,
    out_col: str = "factor",
    guard: ASTGuard | None = None,
    assume_sorted: bool = False,
    offsets: np.ndarray | None = None,
    enforce_complexity: bool = False,
) -> pl.Series:
    """Safely validate and evaluate a DSL expression on a multi-asset panel."""
    active_guard = guard or ASTGuard(ASTGuardConfig(max_depth=12, max_nodes=40, max_constants=10))
    check = active_guard.validate(
        expr_str,
        enforce_complexity=enforce_complexity,
        enforce_originality=False,
    )
    if not check.ok:
        raise ValueError(f"DSL validation failed [{check.reason_code}]: {check.message}")

    work_df = df if assume_sorted else df.sort(["symbol", "timestamp"])
    if offsets is None:
        offsets = compute_group_offsets_df(work_df)

    tree = ast.parse(expr_str.strip(), mode="eval")
    compiler = _DSLCompiler(work_df, offsets=offsets)
    pl_expr, _ = compiler.compile_node(tree)
    final_df = compiler.df.with_columns(
        pl.when(pl_expr.is_finite()).then(pl_expr).otherwise(None).cast(pl.Float64).alias(out_col)
    )
    return final_df.get_column(out_col)


def evaluate_factor_batch(
    df: pl.DataFrame,
    factors: Sequence[tuple[str, str]],
    guard: ASTGuard | None = None,
) -> pl.DataFrame:
    """Evaluate a batch of (factor_name, dsl_expression) pairs onto a sorted panel."""
    sorted_df = df.sort(["symbol", "timestamp"])
    offsets = compute_group_offsets_df(sorted_df)
    active_guard = guard or ASTGuard(ASTGuardConfig(max_depth=12, max_nodes=40, max_constants=10))

    new_series: list[pl.Series] = []
    for name, expr_str in factors:
        s = evaluate_dsl(
            sorted_df,
            expr_str=expr_str,
            out_col=name,
            guard=active_guard,
            assume_sorted=True,
            offsets=offsets,
            enforce_complexity=False,
        )
        new_series.append(s)
    return sorted_df.with_columns(new_series)
