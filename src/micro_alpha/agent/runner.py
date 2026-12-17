"""Closed-loop LLM factor mining runner & 3-way ablation benchmark harness.

Crucial methodological guarantee:
`FactorAgentRunner` ONLY ever receives `train_df` and `val_df`.
The frozen `holdout_df` is NEVER passed into the agent loop and is touched ONLY ONCE
inside `run_ablation_suite` after all factor mining and model hyperparameters are frozen.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from micro_alpha.agent.llm_client import BaseLLMClient
from micro_alpha.agent.memory import CandidateRecord, ExperimentMemory
from micro_alpha.agent.prompts import build_repair_prompt, build_researcher_prompt, build_system_prompt
from micro_alpha.engine.ast_guard import ASTGuard, ASTGuardConfig
from micro_alpha.engine.backtest import BacktestConfig, run_backtest
from micro_alpha.engine.dsl_parser import evaluate_dsl, evaluate_factor_batch
from micro_alpha.engine.evaluator import (
    compute_pairwise_corr_matrix,
    evaluate_factor,
)
from micro_alpha.engine.operators import compute_group_offsets_df
from micro_alpha.engine.seed_factors import SEED_FACTORS
from micro_alpha.modeling.ensemble import fit_and_predict_frozen_split
from micro_alpha.reporting import plot_equity_comparison

logger = logging.getLogger(__name__)


@dataclass
class AdmissionConfig:
    min_val_rank_ic: float = 0.012
    min_val_icir: float = 0.065
    min_oos_retention: float = 0.60
    min_nw_tstat: float = 3.0
    max_abs_corr: float = 0.60
    max_factor_turnover: float = 0.85


class FactorAgentRunner:
    """Executes closed-loop alpha discovery in one of 3 ablation regimes:
      - `zero_shot`: No feedback memory, no AST complexity/originality or corr gate
      - `feedback_no_guard`: Iterative Train/Val feedback, no AST complexity/originality or corr gate
      - `full_closed_loop`: Full AlphaAgent/RD-Agent loop with AST triple guard + corr gate + memory
    """

    def __init__(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        llm_client: BaseLLMClient,
        memory: ExperimentMemory,
        mode: str = "full_closed_loop",
        guard_cfg: ASTGuardConfig | None = None,
        admission_cfg: AdmissionConfig | None = None,
        primary_horizon: int = 4,
        max_repair_attempts: int = 3,
        include_seed_zoo: bool = True,
        seeds_precomputed: bool = False,
        corr_stride: int = 4,
    ) -> None:
        if mode not in {"zero_shot", "feedback_no_guard", "full_closed_loop"}:
            raise ValueError(f"Unsupported mode: {mode}")

        self.mode = mode
        self.llm = llm_client
        self.memory = memory
        self.guard_cfg = guard_cfg or ASTGuardConfig()
        self.guard = ASTGuard(self.guard_cfg)
        self.admission = admission_cfg or AdmissionConfig()
        self.primary_horizon = primary_horizon
        self.max_repair_attempts = max_repair_attempts

        # Pre-sort Train and Val panels once and cache CSR symbol offsets
        self.train_df = train_df.sort(["symbol", "timestamp"])
        self.val_df = val_df.sort(["symbol", "timestamp"])
        self.train_offsets = compute_group_offsets_df(self.train_df)
        self.val_offsets = compute_group_offsets_df(self.val_df)

        # Factor Zoo tracking (only Train & Val live here; Holdout is physically absent!)
        self.zoo_expressions: dict[str, str] = {}
        self.zoo_subtrees: dict[str, frozenset[str]] = {}
        self.zoo_family_counts: dict[str, int] = {
            "order_flow": 0,
            "volume_price": 0,
            "volatility_range": 0,
            "perp_crowding": 0,
            "cross_sectional": 0,
        }

        if include_seed_zoo:
            seed_pairs = [(sf.name, sf.expression) for sf in SEED_FACTORS]
            if not seeds_precomputed:
                self.train_df = evaluate_factor_batch(self.train_df, seed_pairs)
                self.val_df = evaluate_factor_batch(self.val_df, seed_pairs)
            for sf in SEED_FACTORS:
                self.zoo_expressions[sf.name] = sf.expression
                self.zoo_subtrees[sf.name] = self.guard.extract_subtrees(sf.expression)
                self.zoo_family_counts[sf.family] = self.zoo_family_counts.get(sf.family, 0) + 1

        # Build fast cached Train cross-sectional rank table (subsampled every `corr_stride` timestamps)
        # so checking correlation vs 30+ Zoo factors takes ~0.1s instead of re-ranking millions of rows.
        ts_all = self.train_df.select("timestamp").unique().sort("timestamp")
        stride = max(1, corr_stride) if ts_all.height > 2000 else 1
        sampled_ts = ts_all.gather_every(stride).get_column("timestamp").to_list()
        self._corr_mask = (
            (self.train_df.get_column("in_universe"))
            & (self.train_df.get_column("timestamp").is_in(sampled_ts))
        )
        base_corr = self.train_df.filter(self._corr_mask).select(["timestamp", *self.zoo_expressions.keys()])
        if self.zoo_expressions:
            rank_exprs = [
                pl.when(pl.col(c).is_finite())
                .then(pl.col(c))
                .otherwise(None)
                .rank(method="average")
                .over("timestamp")
                .alias(c)
                for c in self.zoo_expressions
            ]
            self._train_zoo_ranks = base_corr.with_columns(rank_exprs)
        else:
            self._train_zoo_ranks = base_corr.select(["timestamp"])

    def _fast_max_zoo_corr(self, cand_series: pl.Series) -> tuple[float, str | None, pl.Series]:
        """Compute max |Spearman RankCorr| against cached pre-ranked Train Zoo factors."""
        zoo_cols = list(self.zoo_expressions.keys())
        cand_sub = cand_series.filter(self._corr_mask).alias("__cand")
        tmp = self._train_zoo_ranks.select(["timestamp"]).with_columns(cand_sub).with_columns(
            pl.when(pl.col("__cand").is_finite())
            .then(pl.col("__cand"))
            .otherwise(None)
            .rank(method="average")
            .over("timestamp")
            .alias("__cand_r")
        )
        cand_r_col = tmp.get_column("__cand_r")
        if not zoo_cols:
            return 0.0, None, cand_r_col

        joined = self._train_zoo_ranks.with_columns(cand_r_col)
        aggs = [pl.corr("__cand_r", c).alias(c) for c in zoo_cols]
        per_ts = joined.group_by("timestamp").agg([pl.len().alias("_n"), *aggs]).filter(pl.col("_n") >= 6)
        if per_ts.height == 0:
            return 0.0, None, cand_r_col

        max_corr = 0.0
        most_corr_col: str | None = None
        for c in zoo_cols:
            vals = per_ts.get_column(c).drop_nulls().to_numpy()
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            mc = abs(float(np.mean(vals)))
            if mc > max_corr:
                max_corr = mc
                most_corr_col = c
        return max_corr, most_corr_col, cand_r_col

    def _sanitize_name(self, raw_name: str, round_idx: int) -> str:
        clean = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(raw_name).lower()).strip("_")
        if not clean or clean[0].isdigit():
            clean = f"alpha_r{round_idx}"
        base = f"ag_{clean[:40]}"
        if base in self.zoo_expressions or base in self.train_df.columns:
            base = f"{base}_r{round_idx}"
        return base

    def run(self, n_rounds: int = 30, run_id: str | None = None) -> tuple[str, dict[str, Any]]:
        rid = run_id or f"{self.mode}_{uuid.uuid4().hex[:8]}"
        self.memory.register_run(
            rid,
            mode=self.mode,
            model=self.llm.model,
            config={
                "n_rounds": n_rounds,
                "primary_horizon": self.primary_horizon,
                "mode": self.mode,
            },
        )

        system_prompt = build_system_prompt(self.guard_cfg)
        include_feedback = self.mode in {"feedback_no_guard", "full_closed_loop"}
        enforce_complexity = self.mode == "full_closed_loop"
        enforce_originality = self.mode == "full_closed_loop"
        enforce_corr_gate = self.mode == "full_closed_loop"

        accepted_new: list[tuple[str, str]] = []

        for r in range(1, n_rounds + 1):
            top_succ = self.memory.get_top_successes(rid, limit=8) if include_feedback else []
            rec_fail = self.memory.get_recent_failures(rid, limit=8) if include_feedback else []
            user_prompt = build_researcher_prompt(
                round_idx=r,
                zoo_family_counts=self.zoo_family_counts,
                top_successes=top_succ,
                recent_failures=rec_fail,
                include_feedback=include_feedback,
            )

            attempts_allowed = self.max_repair_attempts if self.mode != "zero_shot" else 1
            for attempt in range(1, attempts_allowed + 1):
                try:
                    llm_resp = self.llm.chat_json(system_prompt, user_prompt)
                except Exception as exc:
                    logger.warning("[%s] Round %d attempt %d LLM error: %s", self.mode, r, attempt, exc)
                    break

                payload = llm_resp.content
                fname = self._sanitize_name(payload.get("name", f"r{r}"), r)
                family = str(payload.get("family", "order_flow"))
                hypothesis = str(payload.get("hypothesis", ""))
                expr = str(payload.get("expression", "")).strip()

                g_res = self.guard.validate(
                    expr,
                    existing_subtrees=self.zoo_subtrees,
                    enforce_complexity=enforce_complexity,
                    enforce_originality=enforce_originality,
                )

                if not g_res.ok:
                    self.memory.log_candidate(
                        CandidateRecord(
                            run_id=rid,
                            round_idx=r,
                            attempt_idx=attempt,
                            factor_name=fname,
                            family=family,
                            hypothesis=hypothesis,
                            expression=expr,
                            ast_ok=False,
                            ast_reason=g_res.message,
                            ast_depth=g_res.depth,
                            ast_nodes=g_res.node_count,
                            ast_max_jaccard=g_res.max_jaccard,
                            verdict="REJECT",
                            failure_tag=g_res.reason_code,
                            prompt_tokens=llm_resp.prompt_tokens,
                            cache_hit_tokens=llm_resp.cache_hit_tokens,
                            completion_tokens=llm_resp.completion_tokens,
                            cost_usd=llm_resp.cost_usd,
                            latency_ms=llm_resp.latency_ms,
                        )
                    )
                    if attempt < attempts_allowed:
                        user_prompt = build_repair_prompt(payload, g_res.reason_code, g_res.message)
                        continue
                    logger.info(
                        "[%s] R%02d/%02d | %-26s | BLOCKED [%s]",
                        self.mode,
                        r,
                        n_rounds,
                        fname[:26],
                        g_res.reason_code,
                    )
                    break

                try:
                    tr_series = evaluate_dsl(
                        self.train_df,
                        expr,
                        out_col=fname,
                        assume_sorted=True,
                        offsets=self.train_offsets,
                        enforce_complexity=False,
                    )
                    va_series = evaluate_dsl(
                        self.val_df,
                        expr,
                        out_col=fname,
                        assume_sorted=True,
                        offsets=self.val_offsets,
                        enforce_complexity=False,
                    )
                except Exception as exc:
                    self.memory.log_candidate(
                        CandidateRecord(
                            run_id=rid,
                            round_idx=r,
                            attempt_idx=attempt,
                            factor_name=fname,
                            family=family,
                            hypothesis=hypothesis,
                            expression=expr,
                            ast_ok=False,
                            ast_reason=f"EVAL_ERROR: {exc}",
                            ast_depth=g_res.depth,
                            ast_nodes=g_res.node_count,
                            ast_max_jaccard=g_res.max_jaccard,
                            verdict="REJECT",
                            failure_tag="EVAL_ERROR",
                            prompt_tokens=llm_resp.prompt_tokens,
                            cache_hit_tokens=llm_resp.cache_hit_tokens,
                            completion_tokens=llm_resp.completion_tokens,
                            cost_usd=llm_resp.cost_usd,
                            latency_ms=llm_resp.latency_ms,
                        )
                    )
                    break

                tr_tmp = self.train_df.with_columns(tr_series)
                va_tmp = self.val_df.with_columns(va_series)

                tr_ev = evaluate_factor(
                    tr_tmp, fname, primary_horizon=self.primary_horizon, decay_horizons=(self.primary_horizon,)
                )
                va_ev = evaluate_factor(
                    va_tmp, fname, primary_horizon=self.primary_horizon, decay_horizons=(self.primary_horizon,)
                )

                max_corr, most_corr, cand_r_col = self._fast_max_zoo_corr(tr_series)

                same_sign = (tr_ev.mean_rank_ic * va_ev.mean_rank_ic) > 0
                retention = (
                    abs(va_ev.mean_rank_ic) / max(abs(tr_ev.mean_rank_ic), 1e-9)
                    if same_sign and abs(tr_ev.mean_rank_ic) > 1e-6
                    else 0.0
                )

                failure_tag = "NONE"
                verdict = "ACCEPT"

                if enforce_corr_gate and max_corr >= self.admission.max_abs_corr:
                    verdict, failure_tag = "REJECT", "TOO_CORRELATED"
                elif abs(va_ev.mean_rank_ic) < self.admission.min_val_rank_ic or abs(va_ev.icir) < self.admission.min_val_icir:
                    verdict, failure_tag = "REJECT", "WEAK_SIGNAL"
                elif abs(va_ev.nw_tstat) < self.admission.min_nw_tstat:
                    verdict, failure_tag = "REJECT", "INSIGNIFICANT_TSTAT"
                elif not same_sign or retention < self.admission.min_oos_retention:
                    verdict, failure_tag = "REJECT", "OVERFIT_OOS"
                elif va_ev.implied_turnover > self.admission.max_factor_turnover:
                    verdict, failure_tag = "REJECT", "HIGH_TURNOVER"

                self.memory.log_candidate(
                    CandidateRecord(
                        run_id=rid,
                        round_idx=r,
                        attempt_idx=attempt,
                        factor_name=fname,
                        family=family,
                        hypothesis=hypothesis,
                        expression=expr,
                        ast_ok=True,
                        ast_reason="OK",
                        ast_depth=g_res.depth,
                        ast_nodes=g_res.node_count,
                        ast_max_jaccard=g_res.max_jaccard,
                        train_ic=tr_ev.mean_rank_ic,
                        val_ic=va_ev.mean_rank_ic,
                        val_icir=va_ev.icir,
                        val_tstat=va_ev.nw_tstat,
                        oos_retention=retention,
                        implied_turnover=va_ev.implied_turnover,
                        max_zoo_corr=max_corr,
                        most_corr_factor=most_corr,
                        verdict=verdict,
                        failure_tag=failure_tag,
                        prompt_tokens=llm_resp.prompt_tokens,
                        cache_hit_tokens=llm_resp.cache_hit_tokens,
                        completion_tokens=llm_resp.completion_tokens,
                        cost_usd=llm_resp.cost_usd,
                        latency_ms=llm_resp.latency_ms,
                    )
                )

                logger.info(
                    "[%s] R%02d/%02d | %-26s | TrIC=%+.4f VaIC=%+.4f ICIR=%+.3f t=%+.1f corr=%.2f -> %s (%s)",
                    self.mode,
                    r,
                    n_rounds,
                    fname[:26],
                    tr_ev.mean_rank_ic,
                    va_ev.mean_rank_ic,
                    va_ev.icir,
                    va_ev.nw_tstat,
                    max_corr,
                    verdict,
                    failure_tag,
                )

                if verdict == "ACCEPT":
                    self.train_df = tr_tmp
                    self.val_df = va_tmp
                    self._train_zoo_ranks = self._train_zoo_ranks.with_columns(cand_r_col.alias(fname))
                    self.zoo_expressions[fname] = expr
                    self.zoo_subtrees[fname] = g_res.canonical_subtrees
                    self.zoo_family_counts[family] = self.zoo_family_counts.get(family, 0) + 1
                    accepted_new.append((fname, expr))
                break

        stats = self.memory.get_run_stats(rid)
        stats["accepted_new_factors"] = accepted_new
        return rid, stats


def run_ablation_suite(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    holdout_df: pl.DataFrame,
    llm_factory,
    db_path: str | Path,
    n_rounds: int = 30,
    primary_horizon: int = 4,
    guard_cfg: ASTGuardConfig | None = None,
    admission_cfg: AdmissionConfig | None = None,
    backtest_cfg: BacktestConfig | None = None,
    use_catboost: bool = False,
    modes: tuple[str, ...] = ("zero_shot", "feedback_no_guard", "full_closed_loop"),
    plot_equity_path: str | Path | None = "reports/holdout_equity_ablation.png",
    seeds_precomputed: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Run controlled ablation across agent modes + Baseline 0 (Seeds only) and evaluate ONCE on Holdout."""
    memory = ExperimentMemory(db_path)
    bt_cfg = backtest_cfg or BacktestConfig(fee_bps=0.0, turnover_ema_alpha=0.15)
    bt_cfg_1bp = BacktestConfig(
        fee_bps=1.0,
        turnover_ema_alpha=bt_cfg.turnover_ema_alpha,
        rebalance_every=bt_cfg.rebalance_every,
        top_frac=bt_cfg.top_frac,
        deadband=bt_cfg.deadband,
        max_single_weight=bt_cfg.max_single_weight,
        use_inv_vol=bt_cfg.use_inv_vol,
        vol_window=bt_cfg.vol_window,
        include_funding_pnl=bt_cfg.include_funding_pnl,
    )

    seed_pairs = [(sf.name, sf.expression) for sf in SEED_FACTORS]
    seed_cols = [sf.name for sf in SEED_FACTORS]
    if seeds_precomputed:
        logger.info("Using precomputed seed factor panels across Train / Val / Holdout.")
        train_seeds = train_df.sort(["symbol", "timestamp"])
        val_seeds = val_df.sort(["symbol", "timestamp"])
        holdout_seeds = holdout_df.sort(["symbol", "timestamp"])
    else:
        logger.info("Precomputing 25 seed factors once across Train / Val / Holdout...")
        train_seeds = evaluate_factor_batch(train_df, seed_pairs)
        val_seeds = evaluate_factor_batch(val_df, seed_pairs)
        holdout_seeds = evaluate_factor_batch(holdout_df, seed_pairs)
    train_val_seeds = pl.concat([train_seeds, val_seeds], how="vertical").sort(["symbol", "timestamp"])

    # Sample every 4th timestamp on Train for fast exact pairwise correlation summary
    ts_tr = train_seeds.select("timestamp").unique().sort("timestamp")
    corr_sample = train_seeds.filter(
        pl.col("timestamp").is_in(ts_tr.gather_every(max(1, 4 if ts_tr.height > 2000 else 1)).get_column("timestamp").to_list())
    )

    _, seed_mean_corr = compute_pairwise_corr_matrix(corr_sample, seed_cols)
    seed_ml_rep, seed_ho_df = fit_and_predict_frozen_split(
        train_val_seeds,
        holdout_seeds,
        factor_cols=seed_cols,
        primary_horizon=primary_horizon,
        backtest_cfg=bt_cfg,
        use_catboost=use_catboost,
    )
    seed_blend = next(m for m in seed_ml_rep.models if m.model_name == "blend_tree_linear")
    seed_bt_0bp, seed_series = run_backtest(seed_ho_df, "pred_blend_tree_linear", config=bt_cfg)
    seed_bt_1bp, _ = run_backtest(seed_ho_df, "pred_blend_tree_linear", config=bt_cfg_1bp)

    equity_curves: dict[str, dict[str, np.ndarray]] = {"Baseline 0: Seed Zoo (25)": seed_series}

    rows: list[dict[str, Any]] = [
        {
            "config": "Baseline 0: Seed Zoo (25)",
            "ast_pass_rate": 1.0,
            "new_accepted": 0,
            "total_factors": len(seed_cols),
            "mean_pairwise_corr": seed_mean_corr,
            "holdout_rank_ic": seed_blend.eval_report.mean_rank_ic,
            "holdout_icir": seed_blend.eval_report.icir,
            "holdout_tstat": seed_blend.eval_report.nw_tstat,
            "holdout_net_sharpe": seed_bt_0bp.sharpe,
            "holdout_sharpe_1bp": seed_bt_1bp.sharpe,
            "holdout_max_dd": seed_bt_0bp.max_drawdown,
            "cost_usd": 0.0,
            "cache_hit_ratio": 0.0,
        }
    ]

    for mode in modes:
        logger.info("=== Starting Ablation Mode: %s (%d rounds) ===", mode, n_rounds)
        runner = FactorAgentRunner(
            train_df=train_seeds,
            val_df=val_seeds,
            llm_client=llm_factory(),
            memory=memory,
            mode=mode,
            guard_cfg=guard_cfg,
            admission_cfg=admission_cfg,
            primary_horizon=primary_horizon,
            include_seed_zoo=True,
            seeds_precomputed=True,
        )
        _, stats = runner.run(n_rounds=n_rounds)
        new_pairs: list[tuple[str, str]] = stats["accepted_new_factors"]
        all_cols = seed_cols + [name for name, _ in new_pairs]

        trv_full = evaluate_factor_batch(train_val_seeds, new_pairs) if new_pairs else train_val_seeds
        ho_full = evaluate_factor_batch(holdout_seeds, new_pairs) if new_pairs else holdout_seeds
        corr_full = evaluate_factor_batch(corr_sample, new_pairs) if new_pairs else corr_sample

        _, mean_corr = compute_pairwise_corr_matrix(corr_full, all_cols)
        ml_rep, ho_pred_df = fit_and_predict_frozen_split(
            trv_full,
            ho_full,
            factor_cols=all_cols,
            primary_horizon=primary_horizon,
            backtest_cfg=bt_cfg,
            use_catboost=use_catboost,
        )
        blend = next(m for m in ml_rep.models if m.model_name == "blend_tree_linear")
        bt_0bp, mode_series = run_backtest(ho_pred_df, "pred_blend_tree_linear", config=bt_cfg)
        bt_1bp, _ = run_backtest(ho_pred_df, "pred_blend_tree_linear", config=bt_cfg_1bp)
        equity_curves[f"{mode} (+{len(new_pairs)} alphas)"] = mode_series

        tot_att = max(1, int(stats.get("total_attempts") or 1))
        ast_pass = int(stats.get("ast_passed") or 0) / tot_att
        p_tok = max(1, int(stats.get("prompt_tokens") or 0))
        c_hit = int(stats.get("cache_hit_tokens") or 0) / p_tok
        rows.append(
            {
                "config": mode,
                "ast_pass_rate": ast_pass,
                "new_accepted": len(new_pairs),
                "total_factors": len(all_cols),
                "mean_pairwise_corr": mean_corr,
                "holdout_rank_ic": blend.eval_report.mean_rank_ic,
                "holdout_icir": blend.eval_report.icir,
                "holdout_tstat": blend.eval_report.nw_tstat,
                "holdout_net_sharpe": bt_0bp.sharpe,
                "holdout_sharpe_1bp": bt_1bp.sharpe,
                "holdout_max_dd": bt_0bp.max_drawdown,
                "cost_usd": float(stats.get("total_cost_usd") or 0.0),
                "cache_hit_ratio": c_hit,
            }
        )

    if plot_equity_path is not None:
        plot_equity_comparison(
            equity_curves,
            title=f"Frozen 12-Month Holdout Equity ({bt_cfg.fee_bps:.1f}bp Maker, EMA alpha={bt_cfg.turnover_ema_alpha:.2f})",
            out_path=plot_equity_path,
        )

    md_lines = [
        "| Config | AST Pass | New Alphas | Total Zoo | Mean |Corr| | Holdout RankIC | Holdout ICIR | NW t-stat | Sharpe (0bp VIP) | Sharpe (1bp Maker) | Max DD | Cache Hit | Cost ($) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['config']} | {r['ast_pass_rate']:.1%} | {r['new_accepted']} | {r['total_factors']} | "
            f"{r['mean_pairwise_corr']:.3f} | {r['holdout_rank_ic']:+.4f} | {r['holdout_icir']:+.3f} | "
            f"{r['holdout_tstat']:+.2f} | {r['holdout_net_sharpe']:+.2f} | {r['holdout_sharpe_1bp']:+.2f} | "
            f"{r['holdout_max_dd']:.1%} | {r['cache_hit_ratio']:.1%} | {r['cost_usd']:.4f} |"
        )

    return rows, "\n".join(md_lines)
