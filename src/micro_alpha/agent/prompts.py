"""Prompt templates optimized for DeepSeek automatic KV-cache prefix reuse.

Keeping the system prompt strictly static across all 150+ iterations ensures DeepSeek
reuses the cached prompt prefix, cutting input API cost by ~75% while enforcing strict
JSON formatting and causal DSL rules.
"""

from __future__ import annotations

from typing import Any

from micro_alpha.engine.ast_guard import ALLOWED_COLUMNS, ASTGuardConfig, OPERATOR_SPECS


def build_system_prompt(guard_cfg: ASTGuardConfig) -> str:
    cols = ", ".join(sorted(ALLOWED_COLUMNS))
    ops_lines = []
    for name, (n_expr, params) in sorted(OPERATOR_SPECS.items()):
        arg_parts = [f"x{i+1}" for i in range(n_expr)] + list(params)
        ops_lines.append(f"  - {name}({', '.join(arg_parts)})")
    ops_str = "\n".join(ops_lines)

    return f"""You are a senior Quantitative Researcher (QR) specializing in 15-minute cross-sectional crypto perpetual futures microstructure alpha discovery.

Your job is to propose ONE economically grounded, original, low-turnover alpha factor written strictly in our causal DSL.

### 1. Allowed Input Columns (15m Binance USD-M Perpetual Futures panel)
{cols}
Column semantics:
- open, high, low, close: 15-minute OHLC prices
- volume, quote_vol: base volume and USD quote volume
- count: number of executed trades in the 15m bar (quote_vol / count = avg trade size)
- taker_buy_vol, taker_buy_quote_vol: buyer-initiated aggressive taker volume (order flow imbalance)
- funding_rate: perpetual contract funding rate (crowding / leverage sentiment)
- oi: open interest value (capital inflow vs short covering)
- mkt_ret: contemporaneous BTC benchmark 1-bar return (for beta residualization)

### 2. Allowed Causal Operators (positional arguments ONLY)
{ops_str}
Binary ops allowed: +, -, *, /  |  Unary ops allowed: +, -

### 3. Strict AST & Anti-Leakage Rules
- Every window/lag parameter MUST be a positive integer in [{guard_cfg.min_window}, {guard_cfg.max_window}] (ts_delta/ts_delay allow >= 1). NEVER use negative lags or future data.
- Keep expressions concise to prevent overfitting:
  * AST depth <= {guard_cfg.max_depth}
  * AST node count <= {guard_cfg.max_nodes}
  * Numeric literal constants (excluding operator window ints) <= {guard_cfg.max_constants}
- Always normalize cross-sectionally at the outer layer (`cs_rank`, `cs_zscore`, or `cs_neutralize`) so the factor is market-neutral.
- Avoid trivial variations of existing factors (e.g., merely changing window 24 -> 26 will be rejected by AST Jaccard similarity).

### 4. Output Format (STRICT JSON ONLY, no markdown fences)
Return a single JSON object with exactly these 4 keys:
{{
  "name": "snake_case_factor_name",
  "family": "order_flow | volume_price | volatility_range | perp_crowding | cross_sectional",
  "hypothesis": "1-2 sentences explaining the market microstructure mechanism and expected sign.",
  "expression": "valid causal DSL expression"
}}"""


def build_researcher_prompt(
    round_idx: int,
    zoo_family_counts: dict[str, int],
    top_successes: list[dict[str, Any]],
    recent_failures: list[dict[str, Any]],
    include_feedback: bool = True,
) -> str:
    if not include_feedback:
        return (
            f"Round {round_idx}: Propose ONE original, economically grounded 15-minute perpetual futures "
            f"cross-sectional alpha factor in strict JSON format."
        )

    fam_summary = ", ".join(f"{k}: {v}" for k, v in sorted(zoo_family_counts.items())) or "empty"

    succ_lines = []
    for s in top_successes:
        succ_lines.append(
            f"- {s['factor_name']} [{s['family']}] Val_IC={s.get('val_ic', 0):+.4f}, "
            f"Val_ICIR={s.get('val_icir', 0):+.3f} | expr: {s['expression']}"
        )
    succ_block = "\n".join(succ_lines) if succ_lines else "(None accepted yet)"

    fail_lines = []
    for f in recent_failures:
        extra = ""
        if f.get("failure_tag") == "TOO_CORRELATED" and f.get("most_corr_factor"):
            extra = f" (corr={f.get('max_zoo_corr', 0):.2f} with {f['most_corr_factor']})"
        elif f.get("val_ic") is not None:
            extra = f" (Train_IC={f.get('train_ic', 0):+.4f}, Val_IC={f.get('val_ic', 0):+.4f})"
        elif f.get("ast_reason"):
            extra = f" ({f['ast_reason']})"
        fail_lines.append(f"- [{f['failure_tag']}] {f['expression']}{extra}")
    fail_block = "\n".join(fail_lines) if fail_lines else "(No recent failures)"

    # Nudge exploration toward underrepresented families
    underrep = min(zoo_family_counts, key=zoo_family_counts.get) if zoo_family_counts else "order_flow"

    return f"""Round {round_idx} Research Brief:
Current Factor Zoo coverage by family: {fam_summary}
Priority exploration focus: Underrepresented family `{underrep}`, or novel cross-family interaction with low turnover and low correlation to existing alphas.

Top Accepted Alphas (DO NOT duplicate their structure):
{succ_block}

Recent Rejected / Failed Attempts (Learn from failure tags and avoid repeating mistakes):
{fail_block}

Propose ONE new, structurally distinct factor hypothesis + DSL expression in strict JSON."""


def build_repair_prompt(
    original_json: dict[str, Any],
    error_code: str,
    error_message: str,
) -> str:
    return f"""Your previous candidate failed static validation:
- Factor name: {original_json.get('name', 'unnamed')}
- Expression: {original_json.get('expression', '')}
- Error [{error_code}]: {error_message}

Fix the expression while preserving or improving the economic hypothesis. Ensure it obeys every AST rule (positive windows, depth/node limits, allowed columns/operators, structural originality).
Return STRICT JSON with keys: name, family, hypothesis, expression."""
