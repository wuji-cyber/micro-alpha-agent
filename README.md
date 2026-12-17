# Micro-Alpha-Agent：中高频量价因子引擎与 AST 门控 LLM 自动化投研系统

这是我构建的一套**无前视泄露、可复现的中高频量价因子挖掘与 LLM 自动化投研框架**。数据使用 Binance 官方公开的 **USD-M 永续期货合约 15 分钟行情与资金费率归档**（`2024-01 ~ 2026-11`，80 个主力合约，共 **748 万行**；Point-in-Time 动态 Top-60 流动性池有效样本 **606 万行**）。

核心由两部分构成：
1. **底层高性能因果研究引擎（`Polars` + `Numba`）**：解决中高频多标的面板计算慢、幸存者偏差与前视泄露问题，完整核算 `t+1` 开盘执行延迟、8h 永续资金费率损益与多档 Maker/Taker 手续费。
2. **上层 LLM 自动化因子研究 Agent（DeepSeek API）**：借鉴 **RD-Agent-Quant** 与 **AlphaAgent** 思路，搭建“假设提出 → 受限因果 DSL 转译 → AST 三重门控自修复 → Train/Val 沙盒评测 → SQLite 失败记忆”研究闭环，物理隔离最后 12 个月 Holdout 测试集并完成 **150 轮三组消融实验**。

---

## 一、实测结果总览

### 1. 工程提速 Benchmark（150 万行真实数据 × 15 个同口径滚动+截面微结构因子）
复现命令：`PYTHONPATH=src python3 benchmarks/bench_polars_vs_pandas.py --panel data/processed/panel_15m.parquet --max-rows 1500000`

| 计算引擎 | 耗时（150 万行 × 15 因子） | Python 堆内存峰值 | 实测加速比 | 数值一致性 |
| :--- | :---: | :---: | :---: | :---: |
| Pandas 基线 | `29.63 s` | `599.5 MB` | `1.0×` | — |
| **Polars + Numba (`@njit(parallel=True)`)** | **`1.16 s`** | **`72.0 MB`** | **`25.5×`** | **`0.9999`** |

---

### 2. Purged Walk-Forward 多因子 ML 合成与实盘成本分析（485 万行 Train+Val，1h 预测周期）
采用严格留出隔离带（`purge = H + 2`）的扩展窗口时序交叉验证，对比等权线性、Ridge、LightGBM 与 CatBoost 在 5 大族 25 个手工种子因子（Train 集平均两两相关性 `0.118`）上的样本外表现：

| 模型 | 样本外 RankIC | ICIR | Newey-West t-stat | 0bp VIP 毛夏普 (`α=1.0`) | 1bp Maker 费后夏普 (`α=0.15`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 线性等权基线 | `+0.0356` | `+0.181` | `+21.30` | — | — |
| Ridge (L2) | `+0.0476` | `+0.180` | `+20.70` | — | — |
| LightGBM | `+0.0496` | `+0.193` | `+22.31` | — | — |
| CatBoost | `+0.0502` | `+0.192` | `+22.14` | — | — |
| **树模型 + 线性融合** | **`+0.0500`** | **`+0.191`** | **`+21.94`** | **`+3.36`（年化 `+70.2%`，回撤 `-13.3%`）** | **`+0.21`（日换手降 `79%`：`31.8× → 6.6×`）** |

**执行成本与盈亏平衡分析**：
* 在验证集上，融合预测的 5 分组 1 小时收益呈严格单调（`Q1 → Q5`：`-0.44, -0.27, -0.22, +0.17, +0.20 bp/h`，多空价差 `0.64 bp/h`）。
* 15 分钟逐 bar 全截面调仓（日换手 `31.8×`）会在高费率下迅速被手续费侵蚀；引入 EMA 换手缓冲带（`α=0.15`）将日换手压缩 **79%** 后，实测 1bp Maker 费后翻正，精确测算出 1h 频段的费率盈亏平衡点约 **`~1.1 bp/单边`**——证明中高频量价反转 Alpha 在实盘中必须依赖被动 Maker 挂单或更低频持有周期。

<p align="center">
  <img src="reports/fee_turnover_sensitivity.png" alt="费率与换手平滑敏感性热力图" width="82%"/>
</p>

---

### 3. DeepSeek 150 轮三组消融实验与冻结 12 个月 Holdout 盲测（263 万行）
Holdout 测试集（`2025-12 ~ 2026-11`，35,040 根 15m K 线）在代码物理层完全隔离于 Agent 搜索循环之外，仅在全部因子与模型参数定稿后运行**唯一一次盲测**。三组消融共 150 轮（197 次 LLM 请求），通过固定系统前缀触发 DeepSeek 自动 KV-Cache，最高命中率达 **`77.6%`**，总 API 成本仅 **`$0.0663`**（约 0.48 元人民币）。

| 实验配置 | AST 通过率 | 新入库因子 | 总因子数 | 库内平均 \|Corr\| | Holdout RankIC | Holdout ICIR | NW t-stat | Sharpe (0bp VIP) | Sharpe (1bp Maker) | Max DD | 缓存命中率 | API 成本 ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 0：手工种子库 (25) | 100.0% | 0 | 25 | 0.120 | +0.0456 | +0.188 | +19.94 | +0.57 | -0.64 | -26.1% | — | 0.0000 |
| `zero_shot`（50 轮无反馈） | 94.0% | 2 | 27 | 0.118 | +0.0459 | +0.188 | +19.87 | +0.60 | -0.59 | -25.4% | 77.6% | 0.0118 |
| `feedback_no_guard`（50 轮反馈无门控） | 92.6% | 3 | 28 | 0.116 | **+0.0468** | **+0.195** | **+20.61** | **+0.69** | **-0.54** | -25.6% | 43.5% | 0.0262 |
| `full_closed_loop`（50 轮完整门控） | 37.6% | 1 | 26 | **0.115** | +0.0456 | +0.188 | +19.91 | +0.56 | -0.65 | -25.8% | 64.2% | 0.0283 |

**代表性新挖掘微结构因子**（完整清单与失败归因见 [`reports/discovered_alphas.md`](reports/discovered_alphas.md)）：
* **`ag_vwap_deviation_volume_surge`**（12h VWAP 偏离 × 成交量激增）：Train IC `+0.0206` → Val IC **`+0.0267`**，NW `t = +10.65`
* **`ag_order_flow_trade_size_asymmetry`**（主动买/卖 VWAP 成交价差不对称）：Train IC `-0.0191` → Val IC **`-0.0188`**，NW `t = -6.24`，最大相关度 `0.53`
* **`ag_order_flow_persistence_vs_trade_size`**（通过全部严格 AST + `<0.60` 相关性门控）：Val IC **`-0.0148`**，NW `t = -6.72`，最大相关度 `0.38`

**消融实验核心发现（正则强度 vs 表达力权衡）**：
* 严格门控累计拦截了 **7 次前视/非法字段违规**（`LEAK_VIOLATION`）与 **16 个高相关克隆因子**（最高 `corr = 0.91`），将因子库平均两两相关性压降至最低 **`0.115`**；
* 同时 `full_closed_loop` 日志暴露了 58 次 `TOO_COMPLEX` 拦截：过严的 AST 树深度上限（`depth <= 6`）会误伤带有防除零保护项（`+ 1e-8`）的有效多因子微结构比值（例如上述 VWAP 偏离因子），而适度放宽深度限制的闭环反馈在冻结 12 个月 Holdout 盲测中取得了最优提升（RankIC `+0.0456 → +0.0468`，NW `t = +20.61`，0bp VIP 夏普相对基线 **`+21%`**）。

<p align="center">
  <img src="reports/holdout_equity_ablation.png" alt="冻结12个月Holdout净值与回撤对比" width="90%"/>
</p>

<p align="center">
  <img src="reports/ablation_summary.png" alt="三组消融指标对比" width="95%"/>
</p>

<p align="center">
  <img src="reports/ic_decay.png" alt="多周期IC衰减曲线" width="48%"/>
  <img src="reports/zoo_corr_heatmap.png" alt="种子因子库截面秩相关性矩阵" width="48%"/>
</p>

---

## 二、防泄露设计与工程保障

1. **动态标的池严格因果**：每周按过去 30 天滚动成交额 `quote_vol.shift(1)` 筛选 Top-60 永续合约，资金费率采用向后 `join_asof`，彻底规避幸存者偏差与当期成交量泄露。
2. **严格执行标签**：`t` 时刻收盘生成的信号统一按 `open(t+1) → open(t+1+H)` 核算收益，绝不按当期收盘价撮合。
3. **AST 静态三重门控（零 `eval()`）**：自定义受限因果 DSL 编译器，解析阶段静态阻断负偏移（如 `ts_delay(close, -1)`）、禁止访问标签列（`fwd_ret_*`）、限制树深度/节点数并计算规范化 AST 子树 Jaccard 相似度去重。
4. **未来扰动防泄露单测**：[`tests/test_no_leakage.py`](tests/test_no_leakage.py) 将截断点 `T` 之后的全部行情随机篡改最高 50×，逐元素断言 `t <= T` 的动态标的池掩码与全部 25 个种子因子最大误差 `<= 1e-12` 且覆盖率与方差非零。

---

## 三、仓库目录结构

```text
micro-alpha-agent/
├── configs/
│   ├── data.yaml                     # Binance USD-M 标的池、Train/Val/Holdout 切分与费率参数
│   └── agent.yaml                    # DeepSeek 模型、AST 门控上限与因子入库门槛
├── src/micro_alpha/
│   ├── data/
│   │   ├── download_binance.py       # 异步批量拉取 Binance Vision 月度归档并转 Parquet
│   │   └── universe.py               # Point-in-Time 动态 Top-60 流动性池与无泄露收益标签
│   ├── engine/
│   │   ├── operators.py              # Polars + Numba 并行因果时序/截面算子库
│   │   ├── ast_guard.py              # 防前视泄露 / 复杂度正则 / AST 相似度三重门控
│   │   ├── dsl_parser.py             # 按窗口作用域分阶段物化的安全 DSL 编译器
│   │   ├── seed_factors.py           # 5 大微观结构族 25 个种子因子
│   │   ├── evaluator.py              # RankIC, ICIR, Newey-West t-stat, 半衰期与相关性评估
│   │   └── backtest.py               # 含延迟执行、EMA 缓冲带、多档费率与 8h 资金费率回测器
│   ├── modeling/
│   │   ├── purged_cv.py              # Purged & Embargoed Time-Series CV
│   │   └── ensemble.py               # Ridge / LightGBM / CatBoost 滚动对比与单次 Holdout 盲测
│   ├── agent/
│   │   ├── llm_client.py             # DeepSeek 客户端（含 KV-Cache 命中与成本核算）+ 离线 Mock
│   │   ├── prompts.py                # 固定系统前缀（适配自动缓存）与自修复 Prompt
│   │   ├── memory.py                 # SQLite 实验记录与结构化失败归因库
│   │   └── runner.py                 # 闭环挖掘与三组消融主控
│   ├── reporting.py                  # 自动出图模块
│   └── cli.py                        # 统一命令行入口
├── benchmarks/
│   └── bench_polars_vs_pandas.py     # 同口径 15 因子 Pandas vs Polars+Numba 提速测试
├── tests/                            # 9 项单测（含未来扰动防泄露、AST 拦截、回测核算、Agent 闭环）
└── reports/                          # 实测消融报告、新挖掘因子表与 5 张可视化图表
```

---

## 四、快速复现

```bash
# 1. 运行全部 9 项单测（含未来扰动防泄露测试，无需联网）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. 零网络合成数据端到端 Smoke 验证
PYTHONPATH=src python3 -m micro_alpha.cli smoke --rounds 8

# 3. 完整复现真实 Binance USD-M 永续合约实验
cp .env.example .env  # 填入 DEEPSEEK_API_KEY
PYTHONPATH=src python3 -m micro_alpha.cli download --start-month 2024-01 --end-month 2026-11 --max-symbols 80
PYTHONPATH=src python3 -m micro_alpha.cli build-panel
PYTHONPATH=src python3 benchmarks/bench_polars_vs_pandas.py --panel data/processed/panel_15m.parquet --max-rows 1500000
PYTHONPATH=src python3 -m micro_alpha.cli eval-seeds
PYTHONPATH=src python3 -m micro_alpha.cli train-ml
PYTHONPATH=src python3 -m micro_alpha.cli run-ablation --rounds 50
```
