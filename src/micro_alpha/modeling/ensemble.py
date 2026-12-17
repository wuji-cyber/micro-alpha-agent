"""Multi-factor Walk-Forward synthesis: Linear Equal-Weight vs Ridge vs LightGBM vs CatBoost.

All feature transforms (cross-sectional rank centering) and label targets (cross-sectional
demeaned forward return) are computed strictly causally. Models are retrained on purged
expanding/rolling folds and evaluated on post-cost backtest metrics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge

from micro_alpha.engine.backtest import BacktestConfig, BacktestResult, run_backtest
from micro_alpha.engine.evaluator import FactorEvalReport, evaluate_factor
from micro_alpha.modeling.purged_cv import PurgedTimeSeriesSplit


@dataclass
class ModelEvalSummary:
    model_name: str
    eval_report: FactorEvalReport
    backtest: BacktestResult

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "mean_rank_ic": self.eval_report.mean_rank_ic,
            "icir": self.eval_report.icir,
            "nw_tstat": self.eval_report.nw_tstat,
            "sharpe": self.backtest.sharpe,
            "ann_return": self.backtest.ann_return,
            "max_drawdown": self.backtest.max_drawdown,
            "avg_daily_turnover": self.backtest.avg_daily_turnover,
            "fee_bps": self.backtest.fee_bps,
        }


@dataclass
class MLComparisonReport:
    horizon: int
    n_factors: int
    models: list[ModelEvalSummary]
    best_alpha_val: float

    def to_markdown_table(self) -> str:
        lines = [
            "| Model | RankIC | ICIR | NW t-stat | Net Sharpe | Ann. Ret | Max DD | Daily Turnover |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for m in self.models:
            e, b = m.eval_report, m.backtest
            lines.append(
                f"| {m.model_name} | {e.mean_rank_ic:+.4f} | {e.icir:+.3f} | {e.nw_tstat:+.2f} | "
                f"{b.sharpe:+.2f} | {b.ann_return:+.1%} | {b.max_drawdown:.1%} | {b.avg_daily_turnover:.2f}x |"
            )
        return "\n".join(lines)


def _prepare_cs_features(
    df: pl.DataFrame,
    factor_cols: Sequence[str],
    label_col: str,
) -> pl.DataFrame:
    """Apply strictly cross-sectional rank normalization per timestamp (zero lookahead)."""
    exprs = []
    for c in factor_cols:
        valid = pl.when(pl.col("in_universe") & pl.col(c).is_finite()).then(pl.col(c)).otherwise(None)
        rk = valid.rank(method="average").over("timestamp")
        cnt = valid.count().over("timestamp")
        norm = pl.when(cnt > 1).then((rk - 1.0) / (cnt - 1.0) - 0.5).otherwise(0.0).fill_null(0.0)
        exprs.append(norm.alias(f"__cs_{c}"))

    # Cross-sectionally rank-normalized target inside universe (robust to crypto fat tails)
    y_valid = pl.when(pl.col("in_universe") & pl.col(label_col).is_finite()).then(pl.col(label_col)).otherwise(None)
    y_rk = y_valid.rank(method="average").over("timestamp")
    y_cnt = y_valid.count().over("timestamp")
    y_norm = pl.when(y_cnt > 1).then((y_rk - 1.0) / (y_cnt - 1.0) - 0.5).otherwise(None)
    exprs.append(y_norm.alias("__cs_y"))
    return df.with_columns(exprs)


def _fit_predict_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_pred: np.ndarray,
    seed: int = 42,
    use_catboost: bool = True,
) -> dict[str, np.ndarray]:
    preds: dict[str, np.ndarray] = {}

    # 1. Equal-weight signed baseline (sign determined strictly on training fold!)
    y_c = y_train - np.mean(y_train)
    x_c = X_train - np.mean(X_train, axis=0, keepdims=True)
    cov = np.mean(x_c * y_c[:, None], axis=0)
    signs = np.where(cov >= 0.0, 1.0, -1.0)
    preds["equal_weight"] = (X_pred @ signs) / max(1, X_train.shape[1])

    # 2. Ridge regression (L2 regularized linear baseline)
    ridge = Ridge(alpha=500.0)
    ridge.fit(X_train, y_train)
    preds["ridge"] = ridge.predict(X_pred)

    # 3. LightGBM (shallow regularized trees to prevent low-SNR overfitting)
    lgb_model = lgb.LGBMRegressor(
        n_estimators=180,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=5.0,
        reg_lambda=20.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(X_train, y_train)
    preds["lightgbm"] = lgb_model.predict(X_pred)

    # 4. CatBoost (symmetric oblivious trees — strong regularization on noisy financial panels)
    if use_catboost:
        cb_model = CatBoostRegressor(
            iterations=220,
            learning_rate=0.035,
            depth=4,
            l2_leaf_reg=25.0,
            random_seed=seed,
            verbose=0,
        )
        cb_model.fit(X_train, y_train)
        preds["catboost"] = cb_model.predict(X_pred)
        preds["blend_tree_linear"] = 0.25 * preds["ridge"] + 0.40 * preds["lightgbm"] + 0.35 * preds["catboost"]
    else:
        preds["blend_tree_linear"] = 0.35 * preds["ridge"] + 0.65 * preds["lightgbm"]

    return preds


def run_walk_forward_comparison(
    panel: pl.DataFrame,
    factor_cols: Sequence[str],
    primary_horizon: int = 4,
    n_splits: int = 4,
    backtest_cfg: BacktestConfig | None = None,
    use_catboost: bool = True,
    seed: int = 42,
) -> tuple[MLComparisonReport, pl.DataFrame]:
    """Run Purged Walk-Forward out-of-sample comparison across linear and GBDT models."""
    label_col = f"fwd_ret_{primary_horizon}"
    bt_cfg = backtest_cfg or BacktestConfig()

    work = _prepare_cs_features(panel.sort(["timestamp", "symbol"]), factor_cols, label_col)
    ts_df = work.select("timestamp").unique().sort("timestamp").with_row_index("_ti")
    work = work.join(ts_df, on="timestamp", how="left")

    n_ts = ts_df.height
    ts_idx = work.get_column("_ti").to_numpy()
    in_uni = work.get_column("in_universe").to_numpy().astype(bool)

    feat_cols = [f"__cs_{c}" for c in factor_cols]
    X_all = work.select(feat_cols).to_numpy().astype(np.float64)
    y_all = work.get_column("__cs_y").to_numpy().astype(np.float64)
    valid_y = in_uni & np.isfinite(y_all)

    splitter = PurgedTimeSeriesSplit(n_splits=n_splits, purge_bars=primary_horizon + 2)
    model_names = ["equal_weight", "ridge", "lightgbm"] + (["catboost"] if use_catboost else []) + ["blend_tree_linear"]
    oos_preds = {m: np.full(work.height, np.nan, dtype=np.float64) for m in model_names}

    for fold_id, tr_mask, va_mask in splitter.split_masks(ts_idx, n_ts):
        tr_valid = tr_mask & valid_y
        va_valid = va_mask & in_uni
        if np.sum(tr_valid) < 200 or np.sum(va_valid) < 50:
            continue
        fold_preds = _fit_predict_models(
            X_all[tr_valid],
            y_all[tr_valid],
            X_all[va_valid],
            seed=seed + fold_id,
            use_catboost=use_catboost,
        )
        for m, arr in fold_preds.items():
            oos_preds[m][va_valid] = arr

    pred_cols = [pl.Series(name=f"pred_{m}", values=arr, dtype=pl.Float64) for m, arr in oos_preds.items()]
    oos_df = work.with_columns(pred_cols)

    # Filter strictly to OOS timestamps where walk-forward predictions exist
    first_val_ti = min(f.val_start_idx for f in splitter.split(n_ts))
    oos_slice = oos_df.filter(pl.col("_ti") >= first_val_ti)

    summaries: list[ModelEvalSummary] = []
    for m in model_names:
        col = f"pred_{m}"
        ev = evaluate_factor(oos_slice, col, primary_horizon=primary_horizon, decay_horizons=(1, 2, 4, 8, 16))
        bt, _ = run_backtest(oos_slice, col, config=bt_cfg)
        summaries.append(ModelEvalSummary(model_name=m, eval_report=ev, backtest=bt))

    report = MLComparisonReport(
        horizon=primary_horizon,
        n_factors=len(factor_cols),
        models=summaries,
        best_alpha_val=bt_cfg.turnover_ema_alpha,
    )
    return report, oos_slice.drop(["_ti", "__cs_y", *feat_cols])


def fit_and_predict_frozen_split(
    train_val_panel: pl.DataFrame,
    target_panel: pl.DataFrame,
    factor_cols: Sequence[str],
    primary_horizon: int = 4,
    backtest_cfg: BacktestConfig | None = None,
    use_catboost: bool = True,
    seed: int = 42,
) -> tuple[MLComparisonReport, pl.DataFrame]:
    """Train on Train+Val (purging final `horizon+2` bars) and evaluate ONCE on frozen Holdout."""
    label_col = f"fwd_ret_{primary_horizon}"
    bt_cfg = backtest_cfg or BacktestConfig()

    tr_work = _prepare_cs_features(train_val_panel.sort(["timestamp", "symbol"]), factor_cols, label_col)
    te_work = _prepare_cs_features(target_panel.sort(["timestamp", "symbol"]), factor_cols, label_col)

    # Purge last (horizon + 2) timestamps of training set so forward labels never touch Holdout start
    ts_tr = tr_work.select("timestamp").unique().sort("timestamp")
    if ts_tr.height > primary_horizon + 10:
        cutoff_ts = ts_tr.get_column("timestamp")[-(primary_horizon + 3)]
        tr_work = tr_work.filter(pl.col("timestamp") <= cutoff_ts)

    feat_cols = [f"__cs_{c}" for c in factor_cols]
    tr_valid = tr_work.filter(pl.col("in_universe") & pl.col("__cs_y").is_finite())
    X_tr = tr_valid.select(feat_cols).to_numpy().astype(np.float64)
    y_tr = tr_valid.get_column("__cs_y").to_numpy().astype(np.float64)
    X_te = te_work.select(feat_cols).to_numpy().astype(np.float64)

    preds = _fit_predict_models(X_tr, y_tr, X_te, seed=seed, use_catboost=use_catboost)
    pred_cols = [pl.Series(name=f"pred_{m}", values=arr, dtype=pl.Float64) for m, arr in preds.items()]
    te_out = te_work.with_columns(pred_cols)

    summaries: list[ModelEvalSummary] = []
    for m in preds:
        col = f"pred_{m}"
        ev = evaluate_factor(te_out, col, primary_horizon=primary_horizon, decay_horizons=(1, 2, 4, 8, 16))
        bt, _ = run_backtest(te_out, col, config=bt_cfg)
        summaries.append(ModelEvalSummary(model_name=m, eval_report=ev, backtest=bt))

    return (
        MLComparisonReport(
            horizon=primary_horizon,
            n_factors=len(factor_cols),
            models=summaries,
            best_alpha_val=bt_cfg.turnover_ema_alpha,
        ),
        te_out.drop(["__cs_y", *feat_cols]),
    )
