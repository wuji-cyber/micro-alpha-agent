# Micro-Alpha-Agent

**Mid/High-Frequency Volume-Price Alpha Mining Engine × AST-Guarded LLM Quant Research Agent**

A leak-free, reproducible quantitative research engine evaluated on **7.48M rows of real Binance USD-M Perpetual Futures 15-minute data (2024-01 ~ 2026-11, 80 liquid contracts, 6.06M Point-in-Time active Top-60 universe rows)**.

---

## Verified Real-Data Results

### 1. Engineering Speedup Benchmark (1.5M Real Binance Rows × 15 Exact Microstructure Factors)
Reproduce via `PYTHONPATH=src python3 benchmarks/bench_polars_vs_pandas.py --panel data/processed/panel_15m.parquet --max-rows 1500000`:

| Engine | Runtime (1.5M rows × 15 factors) | Python Peak Heap | Speedup | Numerical Parity |
| :--- | :---: | :---: | :---: | :---: |
| Pandas Baseline | `29.63 s` | `599.5 MB` | `1.0×` | — |
| **Polars + Numba (`@njit(parallel=True)`)** | **`1.16 s`** | **`72.0 MB`** | **`25.5×`** | **`0.9999`** |

### 2. Purged Walk-Forward ML Synthesis (4.85M Real Train+Val Rows, 1h Horizon)
Strictly purged expanding-window CV (`purge = H + 2`), dollar-neutral cross-sectional portfolio:

| Model | OOS RankIC | ICIR | NW t-stat | Gross Sharpe (0bp, α=1.0) | 1bp Maker Sharpe (α=0.15) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Equal-Weight Linear | `+0.0356` | `+0.181` | `+21.30` | — | — |
| Ridge (L2) | `+0.0476` | `+0.180` | `+20.70` | — | — |
| LightGBM | `+0.0496` | `+0.193` | `+22.31` | — | — |
| CatBoost | `+0.0502` | `+0.192` | `+22.14` | — | — |
| **Tree + Linear Blend** | **`+0.0500`** | **`+0.191`** | **`+21.94`** | **`+3.36` (`+70.2%` ann, `-13.3%` DD)** | **`+0.21` (TO cut `79%`: `31.8× → 6.6×/d`)** |

> **Execution-Cost Finding**: 5-quantile spread on `Val` is strictly monotonic (`-0.44 → +0.20 bp/h`, spread `0.64 bp/h`), establishing a realistic fee breakeven at `~1.1 bp/side` — confirming passive Maker execution (0–1 bp VIP tier) is essential at 15m–1h horizons.

### 3. 150-Round DeepSeek LLM Ablation & Single-Shot Frozen 12-Month Holdout (`2025-12 ~ 2026-11`, 2.63M Rows)
Holdout is physically excluded from `FactorAgentRunner` and touched **once** after freezing all alphas and model hyperparameters. Total API cost across 150 rounds (197 calls): **`$0.0663`** with up to **`77.6%` prompt KV-cache hit rate**.

| Config | AST Pass | New Alphas | Total Zoo | Mean \|Corr\| | Holdout RankIC | Holdout ICIR | NW t-stat | Sharpe (0bp VIP, α=0.15) | Sharpe (1bp Maker) | Max DD | Cache Hit | Cost ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 0: Seed Zoo (25) | 100.0% | 0 | 25 | 0.120 | +0.0456 | +0.188 | +19.94 | +0.57 | -0.64 | -26.1% | — | 0.0000 |
| `zero_shot` (50 rounds) | 94.0% | 2 | 27 | 0.118 | +0.0459 | +0.188 | +19.87 | +0.60 | -0.59 | -25.4% | 77.6% | 0.0118 |
| `feedback_no_guard` (50 rounds) | 92.6% | 3 | 28 | 0.116 | **+0.0468** | **+0.195** | **+20.61** | **+0.69** | **-0.54** | -25.6% | 43.5% | 0.0262 |
| `full_closed_loop` (50 rounds) | 37.6% | 1 | 26 | **0.115** | +0.0456 | +0.188 | +19.91 | +0.56 | -0.65 | -25.8% | 64.2% | 0.0283 |

**Notable DeepSeek-Discovered Alphas** (see `reports/discovered_alphas.md`):
* `ag_vwap_deviation_volume_surge`: 12h VWAP deviation × volume surge (`Train IC +0.0206`, `Val IC +0.0267`, `NW t = +10.65`)
* `ag_order_flow_trade_size_asymmetry`: Buyer vs. seller VWAP execution price asymmetry (`Val IC -0.0188`, `NW t = -6.24`, `Max Corr 0.53`)
* `ag_order_flow_persistence_vs_trade_size`: Passed all strict AST + `<0.60` corr gates (`Val IC -0.0148`, `NW t = -6.72`, `Max Corr 0.38`)

**Ablation Insight**: Strict AST + correlation gates successfully blocked `7` illegal look-ahead/schema violations and `16` high-correlation clones (up to `corr = 0.91`), lowering Zoo mean pairwise correlation to `0.115`. Meanwhile, `58` rejections under `TOO_COMPLEX` revealed an expressiveness trade-off: overly tight AST depth (`<= 6`) penalized defensive epsilon denominators (`+ 1e-8`) in legitimate multi-term microstructure ratios (e.g., VWAP deviation), explaining why relaxed-depth feedback achieved the strongest Holdout lift (`+21%` relative VIP Sharpe gain, `t-stat +19.94 → +20.61`).

---

## Visual Reports

### Frozen 12-Month Holdout Equity & Drawdown
![Frozen Holdout Equity](reports/holdout_equity_ablation.png)

### 3-Way LLM Ablation Comparison
![Ablation Summary](reports/ablation_summary.png)

### Post-Cost Fee × Turnover Smoothing Sensitivity
![Fee Turnover Sensitivity](reports/fee_turnover_sensitivity.png)

### Multi-Horizon IC Decay & Factor Zoo Correlation Matrix
![IC Decay](reports/ic_decay.png)
![Factor Zoo Correlation](reports/zoo_corr_heatmap.png)

---

## Anti-Leakage Unit Tests & Quickstart

```bash
# Run all 9 unit tests (including strict future-perturbation causality test across all 25 seed factors)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Full real-data reproduction
cp .env.example .env  # set DEEPSEEK_API_KEY
PYTHONPATH=src python3 -m micro_alpha.cli download --start-month 2024-01 --end-month 2026-11 --max-symbols 80
PYTHONPATH=src python3 -m micro_alpha.cli build-panel
PYTHONPATH=src python3 -m micro_alpha.cli eval-seeds
PYTHONPATH=src python3 -m micro_alpha.cli train-ml
PYTHONPATH=src python3 -m micro_alpha.cli run-ablation --rounds 50
```
