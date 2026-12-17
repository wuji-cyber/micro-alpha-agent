"""Command-line entrypoint for Micro-Alpha-Agent workflows."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

import polars as pl

from micro_alpha.agent.llm_client import DeepSeekClient, MockLLMClient
from micro_alpha.agent.memory import ExperimentMemory
from micro_alpha.agent.runner import AdmissionConfig, FactorAgentRunner, run_ablation_suite
from micro_alpha.config import load_dotenv, load_yaml
from micro_alpha.data.download_binance import download_binance_dataset
from micro_alpha.data.universe import build_panel_from_raw, make_synthetic_panel, split_panel
from micro_alpha.engine.ast_guard import ASTGuardConfig
from micro_alpha.engine.backtest import BacktestConfig, run_fee_and_turnover_sweep
from micro_alpha.engine.dsl_parser import evaluate_factor_batch
from micro_alpha.engine.evaluator import compute_pairwise_corr_matrix, evaluate_factor
from micro_alpha.engine.seed_factors import SEED_FACTORS
from micro_alpha.modeling.ensemble import run_walk_forward_comparison
from micro_alpha.reporting import (
    plot_ablation_summary,
    plot_corr_heatmap,
    plot_fee_turnover_heatmap,
    plot_ic_decay,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _load_guard_cfg(agent_cfg: dict) -> ASTGuardConfig:
    g = agent_cfg.get("ast_guard", {})
    return ASTGuardConfig(
        max_depth=int(g.get("max_depth", 5)),
        max_nodes=int(g.get("max_nodes", 15)),
        max_constants=int(g.get("max_constants", 3)),
        min_window=int(g.get("min_window", 2)),
        max_window=int(g.get("max_window", 288)),
        max_ast_jaccard=float(g.get("max_ast_jaccard", 0.75)),
    )


def _load_admission_cfg(agent_cfg: dict) -> AdmissionConfig:
    a = agent_cfg.get("admission", {})
    return AdmissionConfig(
        min_val_rank_ic=float(a.get("min_val_rank_ic", 0.010)),
        min_val_icir=float(a.get("min_val_icir", 0.18)),
        min_oos_retention=float(a.get("min_oos_retention", 0.50)),
        min_nw_tstat=float(a.get("min_nw_tstat", 2.5)),
        max_abs_corr=float(a.get("max_abs_corr", 0.65)),
        max_factor_turnover=float(a.get("max_factor_turnover", 1.40)),
    )


def _make_llm(agent_cfg: dict, use_mock: bool):
    if use_mock:
        return MockLLMClient()
    lcfg = agent_cfg.get("llm", {})
    return DeepSeekClient(
        model=os.getenv("DEEPSEEK_MODEL", lcfg.get("model", "deepseek-chat")),
        base_url=os.getenv("DEEPSEEK_BASE_URL", lcfg.get("base_url", "https://api.deepseek.com")),
        api_key_env=lcfg.get("api_key_env", "DEEPSEEK_API_KEY"),
        temperature=float(lcfg.get("temperature", 0.7)),
        max_tokens=int(lcfg.get("max_tokens", 1200)),
        timeout_seconds=float(lcfg.get("timeout_seconds", 60.0)),
        max_retries=int(lcfg.get("max_retries", 3)),
        price_input_per_m=float(lcfg.get("price_input_per_m", 0.27)),
        price_cache_hit_per_m=float(lcfg.get("price_cache_hit_per_m", 0.07)),
        price_output_per_m=float(lcfg.get("price_output_per_m", 1.10)),
    )


def cmd_download(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.data_config)
    dl = cfg["download"]
    mkt = cfg["market"]
    proxy = args.proxy or os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")
    symbols = [s.strip().upper() for s in args.symbols.split(",")] if args.symbols else None
    summary = asyncio.run(
        download_binance_dataset(
            raw_dir=dl["raw_dir"],
            start_month=args.start_month or dl["start_month"],
            end_month=args.end_month or dl["end_month"],
            interval=mkt["interval"],
            symbols=symbols,
            max_symbols=args.max_symbols,
            include_funding=bool(dl.get("include_funding", True)),
            include_metrics=bool(args.include_metrics),
            max_concurrency=int(dl.get("max_concurrency", 8)),
            base_url=mkt["base_url"],
            proxy=proxy,
        )
    )
    print("Download summary:", summary)


def cmd_build_panel(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.data_config)
    raw_dir = cfg["download"]["raw_dir"]
    out_path = Path(cfg["download"]["processed_dir"]) / f"panel_{cfg['market']['interval']}.parquet"
    panel = build_panel_from_raw(raw_dir, cfg, output_path=out_path)
    print(f"Built panel: {panel.shape} -> {out_path}")
    print(f"Active in_universe rows: {panel.filter(pl.col('in_universe')).height:,}")


def cmd_eval_seeds(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.data_config)
    panel = pl.read_parquet(args.panel)
    splits = split_panel(panel, cfg["splits"])
    horizon = int(cfg["evaluation"]["primary_horizon"])
    decay_h = tuple(cfg["evaluation"]["decay_horizons"])

    seed_pairs = [(sf.name, sf.expression) for sf in SEED_FACTORS]
    tr_eval_df = evaluate_factor_batch(splits["train"], seed_pairs)
    va_eval_df = evaluate_factor_batch(splits["val"], seed_pairs)

    print("| Factor | Family | Train IC | Val IC | Val ICIR | NW t-stat | Half-Life | Turnover |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    decay_top: dict[str, dict[int, float]] = {}
    val_reports = []
    for sf in SEED_FACTORS:
        tr = evaluate_factor(tr_eval_df, sf.name, primary_horizon=horizon, decay_horizons=decay_h)
        va = evaluate_factor(va_eval_df, sf.name, primary_horizon=horizon, decay_horizons=decay_h)
        val_reports.append((sf.name, va))
        hl = f"{va.half_life_bars:.1f}" if va.half_life_bars is not None else "-"
        print(
            f"| {sf.name} | {sf.family} | {tr.mean_rank_ic:+.4f} | {va.mean_rank_ic:+.4f} | "
            f"{va.icir:+.3f} | {va.nw_tstat:+.2f} | {hl} | {va.implied_turnover:.2f} |"
        )
    # Plot top-6 strongest Val |IC| factors decay curves + Train Zoo correlation heatmap
    val_reports.sort(key=lambda x: abs(x[1].mean_rank_ic), reverse=True)
    for name, rep in val_reports[:6]:
        if rep.ic_decay:
            decay_top[name] = rep.ic_decay
    if decay_top:
        plot_ic_decay(decay_top, out_path="reports/ic_decay.png")
    seed_names = [sf.name for sf in SEED_FACTORS]
    corr_mat, mean_corr = compute_pairwise_corr_matrix(tr_eval_df, seed_names)
    plot_corr_heatmap(corr_mat, seed_names, out_path="reports/zoo_corr_heatmap.png")
    print(f"\nSeed Zoo Mean Pairwise |RankCorr| (Train): {mean_corr:.3f}")
    print("Saved charts -> reports/ic_decay.png, reports/zoo_corr_heatmap.png")


def cmd_train_ml(args: argparse.Namespace) -> None:
    cfg = load_yaml(args.data_config)
    panel = pl.read_parquet(args.panel)
    splits = split_panel(panel, cfg["splits"])
    trv = pl.concat([splits["train"], splits["val"]], how="vertical").sort(["symbol", "timestamp"])

    seed_pairs = [(sf.name, sf.expression) for sf in SEED_FACTORS]
    trv_f = evaluate_factor_batch(trv, seed_pairs)
    horizon = int(cfg["evaluation"]["primary_horizon"])
    bt_cfg = BacktestConfig(
        fee_bps=float(cfg["backtest"]["primary_fee_bps"]),
        turnover_ema_alpha=0.30,
        max_single_weight=float(cfg["backtest"]["max_single_weight"]),
    )
    rep, oos_df = run_walk_forward_comparison(
        trv_f,
        factor_cols=[sf.name for sf in SEED_FACTORS],
        primary_horizon=horizon,
        n_splits=4,
        backtest_cfg=bt_cfg,
        use_catboost=not args.no_catboost,
    )
    print("\n=== Purged Walk-Forward ML Comparison (Train+Val OOS) ===")
    print(rep.to_markdown_table())

    sweep = run_fee_and_turnover_sweep(
        oos_df,
        signal_col="pred_blend_tree_linear",
        fee_bps_grid=tuple(cfg["backtest"]["fee_bps_grid"]),
        alpha_grid=tuple(cfg["backtest"]["turnover_ema_alpha_grid"]),
        base_cfg=bt_cfg,
    )
    print("\n=== Fee & Turnover Smoothing Sensitivity (blend_tree_linear) ===")
    print("| EMA Alpha | Fee (bps) | Net Sharpe | Ann. Ret | Max DD | Daily Turnover |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in sweep:
        print(
            f"| {r.turnover_ema_alpha:.2f} | {r.fee_bps:.1f} | {r.sharpe:+.2f} | "
            f"{r.ann_return:+.1%} | {r.max_drawdown:.1%} | {r.avg_daily_turnover:.2f}x |"
        )
    plot_fee_turnover_heatmap(sweep, out_path="reports/fee_turnover_sensitivity.png")
    print("Saved chart -> reports/fee_turnover_sensitivity.png")


def cmd_run_agent(args: argparse.Namespace) -> None:
    dcfg = load_yaml(args.data_config)
    acfg = load_yaml(args.agent_config)
    panel = pl.read_parquet(args.panel)
    splits = split_panel(panel, dcfg["splits"])

    memory = ExperimentMemory(acfg["loop"]["db_path"])
    llm = _make_llm(acfg, use_mock=args.mock)
    runner = FactorAgentRunner(
        train_df=splits["train"],
        val_df=splits["val"],
        llm_client=llm,
        memory=memory,
        mode=args.mode,
        guard_cfg=_load_guard_cfg(acfg),
        admission_cfg=_load_admission_cfg(acfg),
        primary_horizon=int(dcfg["evaluation"]["primary_horizon"]),
        max_repair_attempts=int(acfg["loop"]["max_repair_attempts"]),
    )
    run_id, stats = runner.run(n_rounds=args.rounds)
    print(f"Run `{run_id}` completed:")
    print(stats)


def cmd_run_ablation(args: argparse.Namespace) -> None:
    dcfg = load_yaml(args.data_config)
    acfg = load_yaml(args.agent_config)
    tr_cache = Path("data/processed/train_seeds.parquet")
    va_cache = Path("data/processed/val_seeds.parquet")
    ho_cache = Path("data/processed/holdout_seeds.parquet")
    if tr_cache.exists() and va_cache.exists() and ho_cache.exists():
        train_df = pl.read_parquet(tr_cache)
        val_df = pl.read_parquet(va_cache)
        holdout_df = pl.read_parquet(ho_cache)
        precomputed = True
    else:
        panel = pl.read_parquet(args.panel)
        splits = split_panel(panel, dcfg["splits"])
        train_df, val_df, holdout_df = splits["train"], splits["val"], splits["holdout"]
        precomputed = False

    bt_cfg = BacktestConfig(
        fee_bps=0.0,
        turnover_ema_alpha=0.15,
        max_single_weight=float(dcfg["backtest"]["max_single_weight"]),
    )
    rows, md_table = run_ablation_suite(
        train_df=train_df,
        val_df=val_df,
        holdout_df=holdout_df,
        llm_factory=lambda: _make_llm(acfg, use_mock=args.mock),
        db_path=acfg["loop"]["db_path"],
        n_rounds=args.rounds,
        primary_horizon=int(dcfg["evaluation"]["primary_horizon"]),
        guard_cfg=_load_guard_cfg(acfg),
        admission_cfg=_load_admission_cfg(acfg),
        backtest_cfg=bt_cfg,
        use_catboost=not args.no_catboost,
        seeds_precomputed=precomputed,
    )
    print("\n=== Ablation Study & Frozen Holdout Test Report ===")
    print(md_table)
    out_md = Path("reports/ablation_report.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("# Ablation & Frozen Holdout Report\n\n" + md_table + "\n", encoding="utf-8")
    plot_ablation_summary(rows, out_path="reports/ablation_summary.png")

    # Export accepted factors and failure breakdown from SQLite for README & interview review
    mem = ExperimentMemory(acfg["loop"]["db_path"])
    with mem._connect() as conn:
        run_rows = conn.execute("SELECT run_id, mode, model, created_at FROM runs ORDER BY created_at ASC").fetchall()
    alpha_lines = ["# DeepSeek Discovered Alphas & Failure Attribution\n"]
    for rr in run_rows:
        rid, rmode = rr["run_id"], rr["mode"]
        st = mem.get_run_stats(rid)
        acc = mem.get_accepted_factors(rid)
        alpha_lines.append(f"## Mode: `{rmode}` (`{rid}`)")
        alpha_lines.append(
            f"- Rounds: {st.get('total_rounds')} | Attempts: {st.get('total_attempts')} | "
            f"AST Passed: {st.get('ast_passed')} | Accepted: {st.get('accepted_count')} | "
            f"Cost: ${float(st.get('total_cost_usd') or 0.0):.4f}"
        )
        alpha_lines.append(f"- Failure Breakdown: `{st.get('failure_breakdown')}`\n")
        if acc:
            alpha_lines.append("| Factor | Family | Train IC | Val IC | Val ICIR | NW t-stat | Max Corr | Expression |")
            alpha_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
            for a in acc:
                alpha_lines.append(
                    f"| {a['factor_name']} | {a['family']} | {a['train_ic']:+.4f} | {a['val_ic']:+.4f} | "
                    f"{a['val_icir']:+.3f} | {a['val_tstat']:+.2f} | {a['max_zoo_corr']:.2f} | `{a['expression']}` |"
                )
            alpha_lines.append("")
    Path("reports/discovered_alphas.md").write_text("\n".join(alpha_lines), encoding="utf-8")
    print(f"\nSaved report -> {out_md}, reports/discovered_alphas.md, reports/ablation_summary.png, reports/holdout_equity_ablation.png")


def cmd_smoke(args: argparse.Namespace) -> None:
    """Zero-network end-to-end synthetic validation of the entire pipeline."""
    logger.info("Generating synthetic multi-asset 15m panel...")
    panel = make_synthetic_panel(n_symbols=24, n_bars=900, seed=42)
    ts_unique = panel.select("timestamp").unique().sort("timestamp").get_column("timestamp")
    t_cut1 = ts_unique[450]
    t_cut2 = ts_unique[675]

    train_df = panel.filter(pl.col("timestamp") < t_cut1)
    val_df = panel.filter((pl.col("timestamp") >= t_cut1) & (pl.col("timestamp") < t_cut2))
    holdout_df = panel.filter(pl.col("timestamp") >= t_cut2)

    guard_cfg = ASTGuardConfig(max_depth=7, max_nodes=22, max_constants=4)
    adm_cfg = AdmissionConfig(
        min_val_rank_ic=0.008,
        min_val_icir=0.08,
        min_oos_retention=0.35,
        min_nw_tstat=1.2,
        max_abs_corr=0.70,
    )
    bt_cfg = BacktestConfig(fee_bps=2.5, turnover_ema_alpha=0.30, max_single_weight=0.10, vol_window=48)

    _, md_table = run_ablation_suite(
        train_df=train_df,
        val_df=val_df,
        holdout_df=holdout_df,
        llm_factory=MockLLMClient,
        db_path="runs/smoke_experiments.db",
        n_rounds=args.rounds,
        primary_horizon=4,
        guard_cfg=guard_cfg,
        admission_cfg=adm_cfg,
        backtest_cfg=bt_cfg,
        use_catboost=False,
    )
    print("\n=== Synthetic End-to-End Smoke Ablation Report ===")
    print(md_table)


def main() -> None:
    load_dotenv(".env")
    parser = argparse.ArgumentParser(prog="micro-alpha", description="Mid/High-frequency quant alpha & LLM agent CLI")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--agent-config", default="configs/agent.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download Binance USD-M Futures archives to Parquet")
    p_dl.add_argument("--start-month", default=None)
    p_dl.add_argument("--end-month", default=None)
    p_dl.add_argument("--symbols", default=None, help="Comma-separated symbol override, e.g. BTCUSDT,ETHUSDT")
    p_dl.add_argument("--max-symbols", type=int, default=80)
    p_dl.add_argument("--include-metrics", action="store_true", help="Also download daily OI & L/S metrics")
    p_dl.add_argument("--proxy", default=None)
    p_dl.set_defaults(func=cmd_download)

    p_bp = sub.add_parser("build-panel", help="Build Point-in-Time universe Parquet panel")
    p_bp.set_defaults(func=cmd_build_panel)

    p_es = sub.add_parser("eval-seeds", help="Evaluate 25 seed factors on Train/Val")
    p_es.add_argument("--panel", default="data/processed/panel_15m.parquet")
    p_es.set_defaults(func=cmd_eval_seeds)

    p_ml = sub.add_parser("train-ml", help="Run Purged Walk-Forward ML comparison & fee sweep")
    p_ml.add_argument("--panel", default="data/processed/panel_15m.parquet")
    p_ml.add_argument("--no-catboost", action="store_true")
    p_ml.set_defaults(func=cmd_train_ml)

    p_ag = sub.add_parser("run-agent", help="Run DeepSeek (or --mock) factor research loop")
    p_ag.add_argument("--panel", default="data/processed/panel_15m.parquet")
    p_ag.add_argument("--mode", default="full_closed_loop", choices=["zero_shot", "feedback_no_guard", "full_closed_loop"])
    p_ag.add_argument("--rounds", type=int, default=50)
    p_ag.add_argument("--mock", action="store_true")
    p_ag.set_defaults(func=cmd_run_agent)

    p_ab = sub.add_parser("run-ablation", help="Run 3-way ablation + single-shot frozen Holdout blind test")
    p_ab.add_argument("--panel", default="data/processed/panel_15m.parquet")
    p_ab.add_argument("--rounds", type=int, default=50)
    p_ab.add_argument("--mock", action="store_true")
    p_ab.add_argument("--no-catboost", action="store_true")
    p_ab.set_defaults(func=cmd_run_ablation)

    p_sm = sub.add_parser("smoke", help="Run zero-network synthetic end-to-end smoke validation")
    p_sm.add_argument("--rounds", type=int, default=8)
    p_sm.set_defaults(func=cmd_smoke)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
