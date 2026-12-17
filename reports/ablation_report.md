# Ablation & Frozen Holdout Report

| Config | AST Pass | New Alphas | Total Zoo | Mean |Corr| | Holdout RankIC | Holdout ICIR | NW t-stat | Sharpe (0bp VIP) | Sharpe (1bp Maker) | Max DD | Cache Hit | Cost ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 0: Seed Zoo (25) | 100.0% | 0 | 25 | 0.120 | +0.0456 | +0.188 | +19.94 | +0.57 | -0.64 | -26.1% | 0.0% | 0.0000 |
| zero_shot | 94.0% | 2 | 27 | 0.118 | +0.0459 | +0.188 | +19.87 | +0.60 | -0.59 | -25.4% | 77.6% | 0.0118 |
| feedback_no_guard | 92.6% | 3 | 28 | 0.116 | +0.0468 | +0.195 | +20.61 | +0.69 | -0.54 | -25.6% | 43.5% | 0.0262 |
| full_closed_loop | 37.6% | 1 | 26 | 0.115 | +0.0456 | +0.188 | +19.91 | +0.56 | -0.65 | -25.8% | 64.2% | 0.0283 |
