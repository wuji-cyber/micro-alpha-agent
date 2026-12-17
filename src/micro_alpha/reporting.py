"""Publication-grade quant research plotting utilities for GitHub README & reports."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/micro_alpha_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from micro_alpha.engine.backtest import BacktestResult


def plot_fee_turnover_heatmap(
    sweep: Sequence[BacktestResult],
    out_path: str | Path = "reports/fee_turnover_sensitivity.png",
) -> Path:
    alphas = sorted({r.turnover_ema_alpha for r in sweep}, reverse=True)
    fees = sorted({r.fee_bps for r in sweep})
    mat = np.zeros((len(alphas), len(fees)), dtype=np.float64)
    to_map = {}
    for r in sweep:
        ai = alphas.index(r.turnover_ema_alpha)
        fi = fees.index(r.fee_bps)
        mat[ai, fi] = r.sharpe
        to_map[r.turnover_ema_alpha] = r.avg_daily_turnover

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    vmax = max(1.0, float(np.max(np.abs(mat))))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(fees)))
    ax.set_xticklabels([f"{f:.1f} bp" for f in fees])
    ax.set_yticks(range(len(alphas)))
    ax.set_yticklabels([f"alpha={a:.2f} (TO={to_map[a]:.1f}x/d)" for a in alphas])
    ax.set_xlabel("One-Way Transaction Fee Tier")
    ax.set_ylabel("Turnover EMA Smoothing")
    ax.set_title("Post-Cost Annualized Sharpe Sensitivity (Fee × Turnover Smoothing)")

    for i in range(len(alphas)):
        for j in range(len(fees)):
            ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", color="black", fontsize=10, fontweight="bold")

    fig.colorbar(im, ax=ax, label="Net Sharpe")
    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_equity_comparison(
    curves: dict[str, dict[str, np.ndarray]],
    title: str = "Frozen Holdout Net Equity & Drawdown (2.5 bp Fee + Funding)",
    out_path: str | Path = "reports/holdout_equity_ablation.png",
) -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.0), dpi=150, sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})

    for label, series in curves.items():
        eq = series["equity"]
        dd = series["drawdown"] * 100.0
        x = np.arange(eq.shape[0])
        ax1.plot(x, eq, linewidth=1.6, label=label)
        ax2.plot(x, dd, linewidth=1.2, label=label)

    ax1.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax1.set_ylabel("Cumulative Net Equity")
    ax1.set_title(title)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", fontsize=8.5)

    ax2.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("15-Minute Bar Index (Holdout Period)")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_ic_decay(
    decay_map: dict[str, dict[int, float]],
    out_path: str | Path = "reports/ic_decay.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=150)
    for name, d in decay_map.items():
        hs = sorted(d.keys())
        vals = [abs(d[h]) for h in hs]
        ax.plot(hs, vals, marker="o", linewidth=1.8, label=name)
    ax.set_xlabel("Forecast Horizon H (15m Bars)")
    ax.set_ylabel("|Mean Cross-Sectional RankIC|")
    ax.set_title("Multi-Horizon Signal Decay Across Alpha Families")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_corr_heatmap(
    corr_mat: np.ndarray,
    labels: Sequence[str],
    out_path: str | Path = "reports/zoo_corr_heatmap.png",
) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=150)
    im = ax.imshow(np.abs(corr_mat), cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6.5)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_title("Factor Zoo Pairwise |Spearman Rank Correlation| (Train Split)")
    fig.colorbar(im, ax=ax, label="|Rank Corr|")
    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_ablation_summary(
    rows: list[dict[str, Any]],
    out_path: str | Path = "reports/ablation_summary.png",
) -> Path:
    names = [r["config"] for r in rows]
    sharpes = [r["holdout_net_sharpe"] for r in rows]
    ics = [r["holdout_rank_ic"] for r in rows]
    corrs = [r["mean_pairwise_corr"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=150)
    x = np.arange(len(names))

    axes[0].bar(x, ics, color="#2b6cb0")
    axes[0].set_title("Frozen Holdout RankIC")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, sharpes, color="#2f855a")
    axes[1].set_title("Frozen Holdout Net Sharpe")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(x, corrs, color="#c05621")
    axes[2].set_title("Mean Pairwise |Corr| (Lower = Less Crowding)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p
