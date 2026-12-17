# DeepSeek Discovered Alphas & Failure Attribution

## Mode: `zero_shot` (`zero_shot_c259c0f9`)
- Rounds: 50 | Attempts: 50 | AST Passed: 47 | Accepted: 2 | Cost: $0.0118
- Failure Breakdown: `{'HIGH_TURNOVER': 1, 'LEAK_VIOLATION': 3, 'WEAK_SIGNAL': 44}`

| Factor | Family | Train IC | Val IC | Val ICIR | NW t-stat | Max Corr | Expression |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| ag_taker_buy_pressure_quiet_breakout | order_flow | +0.0392 | +0.0323 | +0.098 | +8.52 | 0.91 | `cs_rank(cs_neutralize(ts_mean(taker_buy_quote_vol / (quote_vol + 1e-9), 8) / (ts_mean((high - low) / close, 32) + 1e-9), mkt_ret))` |
| ag_taker_flow_small_trade_persistence | order_flow | -0.0106 | -0.0152 | -0.080 | -7.00 | 0.34 | `cs_neutralize(ts_mean(cs_rank(taker_buy_quote_vol / (quote_vol + 1e-9)) - cs_rank(quote_vol / (count + 1e-9)), 8), mkt_ret)` |

## Mode: `feedback_no_guard` (`feedback_no_guard_d4d146af`)
- Rounds: 50 | Attempts: 54 | AST Passed: 50 | Accepted: 3 | Cost: $0.0262
- Failure Breakdown: `{'LEAK_VIOLATION': 4, 'WEAK_SIGNAL': 47}`

| Factor | Family | Train IC | Val IC | Val ICIR | NW t-stat | Max Corr | Expression |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| ag_vwap_deviation_volume_surge | volume_price | +0.0206 | +0.0267 | +0.122 | +10.65 | 0.69 | `cs_rank(-(close / (ts_sum(close * quote_vol, 48) / ts_sum(quote_vol, 48)) - 1) * (ts_mean(quote_vol, 48) / ts_mean(quote_vol, 192)))` |
| ag_range_compression_flow_confirm | volatility_range | -0.0120 | -0.0144 | -0.081 | -7.10 | 0.64 | `cs_rank((ts_mean(high - low, 16) / (ts_mean(high - low, 96) + 1e-8)) * (ts_mean(taker_buy_quote_vol, 16) / (ts_mean(quote_vol, 16) + 1e-8)))` |
| ag_order_flow_trade_size_asymmetry | order_flow | -0.0191 | -0.0188 | -0.072 | -6.24 | 0.53 | `cs_rank(ts_mean(taker_buy_quote_vol / (taker_buy_vol + 1e-8), 48) / ts_mean((quote_vol - taker_buy_quote_vol) / ((volume - taker_buy_vol) + 1e-8), 48))` |

## Mode: `full_closed_loop` (`full_closed_loop_278d5185`)
- Rounds: 50 | Attempts: 93 | AST Passed: 35 | Accepted: 1 | Cost: $0.0283
- Failure Breakdown: `{'TOO_COMPLEX': 58, 'TOO_CORRELATED': 16, 'WEAK_SIGNAL': 18}`

| Factor | Family | Train IC | Val IC | Val ICIR | NW t-stat | Max Corr | Expression |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| ag_order_flow_persistence_vs_trade_size | order_flow | -0.0098 | -0.0148 | -0.077 | -6.72 | 0.38 | `cs_rank(ts_mean(taker_buy_quote_vol / (quote_vol + 1), 24) - ts_mean(quote_vol / (count + 1), 24))` |
