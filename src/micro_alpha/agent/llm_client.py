"""LLM client wrapper supporting DeepSeek (OpenAI-compatible) + offline Mock client."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class LLMResponse:
    content: dict[str, Any]
    raw_text: str
    prompt_tokens: int
    cache_hit_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float


class BaseLLMClient(Protocol):
    model: str

    def chat_json(self, system_prompt: str, user_prompt: str) -> LLMResponse: ...


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
    raise ValueError(f"LLM did not return a valid JSON object: {text[:200]}")


class DeepSeekClient:
    """OpenAI-SDK client configured for DeepSeek API with automatic cache-hit accounting."""

    def __init__(
        self,
        model: str = "deepseek-chat",
        base_url: str = "https://api.deepseek.com",
        api_key: str | None = None,
        api_key_env: str = "DEEPSEEK_API_KEY",
        temperature: float = 0.7,
        max_tokens: int = 1200,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        price_input_per_m: float = 0.27,
        price_cache_hit_per_m: float = 0.07,
        price_output_per_m: float = 1.10,
    ) -> None:
        from openai import OpenAI

        resolved_key = api_key or os.getenv(api_key_env)
        if not resolved_key:
            raise RuntimeError(
                f"Missing DeepSeek API key. Export `{api_key_env}` (or configure .env) before running live agent."
            )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.price_input_per_m = price_input_per_m
        self.price_cache_hit_per_m = price_cache_hit_per_m
        self.price_output_per_m = price_output_per_m
        self._client = OpenAI(api_key=resolved_key, base_url=base_url, timeout=timeout_seconds)

    def chat_json(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                raw_text = resp.choices[0].message.content or "{}"
                parsed = _parse_json_object(raw_text)

                usage = resp.usage
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                # DeepSeek exposes prompt_cache_hit_tokens directly or via prompt_tokens_details.cached_tokens
                cache_hit = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
                if cache_hit == 0 and getattr(usage, "prompt_tokens_details", None) is not None:
                    cache_hit = int(getattr(usage.prompt_tokens_details, "cached_tokens", 0) or 0)
                cache_miss = max(0, p_tok - cache_hit)

                cost = (
                    (cache_miss / 1e6) * self.price_input_per_m
                    + (cache_hit / 1e6) * self.price_cache_hit_per_m
                    + (c_tok / 1e6) * self.price_output_per_m
                )
                return LLMResponse(
                    content=parsed,
                    raw_text=raw_text,
                    prompt_tokens=p_tok,
                    cache_hit_tokens=cache_hit,
                    completion_tokens=c_tok,
                    cost_usd=cost,
                    latency_ms=latency_ms,
                )
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"DeepSeek API call failed after {self.max_retries} retries: {last_err}")


class MockLLMClient:
    """Deterministic offline mock client for unit tests, CI, and zero-cost dry runs.

    Intentionally emits a realistic mix of:
      - High-signal novel microstructure expressions (order flow / funding / residual)
      - An illegal look-ahead expression (`ts_delay(close, -1)`) to exercise Anti-Leak Guard + Self-Repair
      - An overly nested expression to exercise Complexity Guard
      - Near-duplicate expressions to exercise AST Originality / Correlation Gates
    """

    def __init__(self) -> None:
        self.model = "mock-deepseek-chat"
        self._idx = 0
        self._script: list[dict[str, str]] = [
            {
                "name": "mock_leak_attempt",
                "family": "order_flow",
                "hypothesis": "Deliberate look-ahead test that must be blocked by ASTGuard.",
                "expression": "cs_rank(ts_delay(close, -1) / close)",
            },
            {
                "name": "mock_ofi_ewm_clean",
                "family": "order_flow",
                "hypothesis": "Smoothed aggressive taker buy ratio predicts short-horizon continuation.",
                "expression": "cs_zscore(ewm_mean(taker_buy_vol / volume, 12))",
            },
            {
                "name": "mock_funding_slope_rev",
                "family": "perp_crowding",
                "hypothesis": "Rising funding rate slope identifies accelerating long crowding.",
                "expression": "-cs_rank(ts_slope(funding_rate, 24))",
            },
            {
                "name": "mock_ofi_fund_interaction",
                "family": "perp_crowding",
                "hypothesis": "High taker buy intensity coupled with subdued funding indicates uncrowded buying.",
                "expression": "cs_zscore(ewm_mean(taker_buy_quote_vol / quote_vol, 8)) - cs_zscore(ewm_mean(funding_rate, 16))",
            },
            {
                "name": "mock_over_complex",
                "family": "volume_price",
                "hypothesis": "Overly nested expression to test complexity gate.",
                "expression": "cs_rank(ts_mean(ts_std(ts_decay(ts_rank(abs(close - open) / (high - low + 0.001), 16), 8), 12), 6))",
            },
            {
                "name": "mock_net_taker_dollar_decay",
                "family": "order_flow",
                "hypothesis": "Decayed buyer-minus-seller dollar flow normalized by volume captures smart flow.",
                "expression": "cs_rank(ts_decay(taker_buy_quote_vol / quote_vol, 8))",
            },
            {
                "name": "mock_btc_neutral_short_rev",
                "family": "cross_sectional",
                "hypothesis": "Short-horizon idiosyncratic return neutralized by funding predicts mean reversion.",
                "expression": "-cs_neutralize(ts_delta(close, 2) / ts_delay(close, 2), funding_rate)",
            },
            {
                "name": "mock_trade_size_vol_adj",
                "family": "perp_crowding",
                "hypothesis": "Average trade size expansion scaled by intrabar range reflects steady institutional positioning.",
                "expression": "cs_zscore((quote_vol / count) / (ts_mean((high - low) / close, 12) + 0.001))",
            },
            {
                "name": "mock_trade_count_momentum",
                "family": "volume_price",
                "hypothesis": "Change in trade arrival intensity relative to 24-bar mean detects order-flow bursts.",
                "expression": "cs_zscore(ts_mean(count, 4) / ts_mean(count, 24))",
            },
            {
                "name": "mock_funding_rank_decay",
                "family": "perp_crowding",
                "hypothesis": "Decayed cross-sectional funding rate captures persistent carry & squeeze reversal.",
                "expression": "-cs_zscore(ts_decay(funding_rate, 24))",
            },
        ]

    def chat_json(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        if "failed static validation" in user_prompt:
            # Repair response: return a clean valid expression
            payload = {
                "name": f"mock_repaired_{self._idx}",
                "family": "order_flow",
                "hypothesis": "Repaired causal expression after AST guardrail rejection.",
                "expression": f"cs_zscore(ts_decay(taker_buy_vol / volume, {6 + (self._idx % 5) * 4}))",
            }
        else:
            payload = dict(self._script[self._idx % len(self._script)])
            if self._idx >= len(self._script):
                payload["name"] = f"{payload['name']}_{self._idx}"
            self._idx += 1

        raw = json.dumps(payload, ensure_ascii=False)
        return LLMResponse(
            content=payload,
            raw_text=raw,
            prompt_tokens=600,
            cache_hit_tokens=450,
            completion_tokens=90,
            cost_usd=0.00018,
            latency_ms=1.0,
        )
