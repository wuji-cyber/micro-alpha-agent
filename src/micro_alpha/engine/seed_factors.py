"""25 economically grounded microstructure seed factors across 5 alpha families.

Every seed factor is written in the restricted causal DSL and validated against ASTGuard.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeedFactor:
    name: str
    family: str
    hypothesis: str
    expression: str


SEED_FACTORS: list[SeedFactor] = [
    # ------------------------------------------------------------------
    # Family 1: Order Flow & Aggressive Taker Imbalance
    # ------------------------------------------------------------------
    SeedFactor(
        name="of_tbr_zscore_24",
        family="order_flow",
        hypothesis="Short-term persistent taker buy imbalance signals directional institutional flow.",
        expression="cs_zscore(ts_mean(taker_buy_vol / volume, 24))",
    ),
    SeedFactor(
        name="of_tbr_mom_diff",
        family="order_flow",
        hypothesis="Acceleration in taker buy share (4-bar vs 32-bar) captures fresh order-flow entry.",
        expression="cs_rank(ts_mean(taker_buy_quote_vol / quote_vol, 4) - ts_mean(taker_buy_quote_vol / quote_vol, 32))",
    ),
    SeedFactor(
        name="of_signed_imbalance_decay",
        family="order_flow",
        hypothesis="Linearly decayed net buyer-initiated volume imbalance weighs recent flow most heavily.",
        expression="cs_zscore(ts_decay((2 * taker_buy_quote_vol - quote_vol) / quote_vol, 16))",
    ),
    SeedFactor(
        name="of_trade_size_weighted_ret",
        family="order_flow",
        hypothesis="Returns accompanied by larger average trade size reflect informed block flow.",
        expression="cs_rank(ts_mean((close - open) / open * log1p(quote_vol / count), 12))",
    ),
    SeedFactor(
        name="of_taker_surge_ratio",
        family="order_flow",
        hypothesis="Abnormal spike in taker buy dollar flow relative to trailing 48-bar baseline.",
        expression="cs_zscore(taker_buy_quote_vol / ts_mean(taker_buy_quote_vol, 48))",
    ),
    # ------------------------------------------------------------------
    # Family 2: Volume-Price Microstructure & Liquidity Impact
    # ------------------------------------------------------------------
    SeedFactor(
        name="vp_ret_vol_corr_24",
        family="volume_price",
        hypothesis="Negative price-volume correlation detects exhausting moves prone to reversal.",
        expression="-cs_rank(ts_corr(ts_delta(close, 1) / ts_delay(close, 1), log1p(volume), 24))",
    ),
    SeedFactor(
        name="vp_amihud_illiquidity_24",
        family="volume_price",
        hypothesis="Higher price impact per dollar traded predicts short-horizon liquidity premium.",
        expression="cs_zscore(ts_mean(abs(close - open) / close / log1p(quote_vol), 24))",
    ),
    SeedFactor(
        name="vp_amihud_change",
        family="volume_price",
        hypothesis="Sudden thinning of order book depth relative to 2-day average signals regime shift.",
        expression="cs_rank(ts_mean(abs(close - open) / quote_vol, 8) / ts_mean(abs(close - open) / quote_vol, 96))",
    ),
    SeedFactor(
        name="vp_volume_surprise_rev",
        family="volume_price",
        hypothesis="High-volume short-term return spikes mean-revert once liquidity providers replenish.",
        expression="-cs_rank((ts_delta(close, 4) / ts_delay(close, 4)) * (volume / ts_mean(volume, 48)))",
    ),
    SeedFactor(
        name="vp_count_intensity_corr",
        family="volume_price",
        hypothesis="Divergence between trade arrival rate and price trend reveals retail crowding.",
        expression="-cs_zscore(ts_corr(close, log1p(count), 32))",
    ),
    # ------------------------------------------------------------------
    # Family 3: K-Line Range, Skewness & Volatility Structure
    # ------------------------------------------------------------------
    SeedFactor(
        name="vol_clv_ewm_16",
        family="volatility_range",
        hypothesis="Persistent closing near bar highs indicates sustained intra-bar buying pressure.",
        expression="cs_zscore(ewm_mean((2 * close - high - low) / (high - low + 0.0001), 16))",
    ),
    SeedFactor(
        name="vol_range_ratio_8_64",
        family="volatility_range",
        hypothesis="Volatility compression (short vs long intrabar range) precedes directional breakout.",
        expression="-cs_rank(ts_mean((high - low) / close, 8) / ts_mean((high - low) / close, 64))",
    ),
    SeedFactor(
        name="vol_ret_skew_48",
        family="volatility_range",
        hypothesis="Positively skewed intraday returns attract lottery demand and subsequently underperform.",
        expression="-cs_rank(ts_skew(ts_delta(close, 1) / ts_delay(close, 1), 48))",
    ),
    SeedFactor(
        name="vol_upper_shadow_pressure",
        family="volatility_range",
        hypothesis="Repeated upper-wick rejections reflect passive limit-sell walls overhead.",
        expression="-cs_zscore(ts_mean((high - close) / (high - low + 0.0001), 12))",
    ),
    SeedFactor(
        name="vol_realized_std_rev",
        family="volatility_range",
        hypothesis="Cross-sectional low-volatility anomaly at intraday horizons avoids unstable tail drops.",
        expression="-cs_rank(ts_std(ts_delta(close, 1) / ts_delay(close, 1), 48))",
    ),
    # ------------------------------------------------------------------
    # Family 4: Perpetual Futures Crowding (Funding Rate & OI)
    # ------------------------------------------------------------------
    SeedFactor(
        name="perp_funding_crowding_rev",
        family="perp_crowding",
        hypothesis="Extreme positive funding rates signal overcrowded leveraged longs prone to squeeze.",
        expression="-cs_zscore(ts_mean(funding_rate, 32))",
    ),
    SeedFactor(
        name="perp_funding_delta_rev",
        family="perp_crowding",
        hypothesis="Rapid upward jump in funding rate identifies overheated chase buying.",
        expression="-cs_rank(ts_delta(funding_rate, 32))",
    ),
    SeedFactor(
        name="perp_funding_vol_32",
        family="perp_crowding",
        hypothesis="Elevated funding-rate dispersion reflects unstable leverage positioning.",
        expression="-cs_zscore(ts_std(funding_rate, 32))",
    ),
    SeedFactor(
        name="perp_avg_trade_size_surge",
        family="perp_crowding",
        hypothesis="Spike in average USD trade size relative to 48-bar baseline captures whale repositioning.",
        expression="-cs_rank((quote_vol / count) / ts_mean(quote_vol / count, 48))",
    ),
    SeedFactor(
        name="perp_funding_x_tbr",
        family="perp_crowding",
        hypothesis="High taker buying despite negative funding suggests short-covering strength.",
        expression="cs_zscore(ts_mean(taker_buy_vol / volume, 16) - cs_zscore(funding_rate))",
    ),
    # ------------------------------------------------------------------
    # Family 5: Cross-Sectional & Beta-Neutral Residual Momentum/Reversal
    # ------------------------------------------------------------------
    SeedFactor(
        name="cs_idio_rev_4",
        family="cross_sectional",
        hypothesis="1-hour idiosyncratic return residual after stripping BTC market beta mean-reverts.",
        expression="-cs_rank(ts_sum(ts_beta_resid(ts_delta(close, 1) / ts_delay(close, 1), mkt_ret, 64), 4))",
    ),
    SeedFactor(
        name="cs_idio_mom_48",
        family="cross_sectional",
        hypothesis="12-hour idiosyncratic residual trend exhibits intermediate-horizon continuation.",
        expression="cs_rank(ts_sum(ts_beta_resid(ts_delta(close, 1) / ts_delay(close, 1), mkt_ret, 96), 48))",
    ),
    SeedFactor(
        name="cs_idio_vol_48",
        family="cross_sectional",
        hypothesis="High idiosyncratic volatility predicts cross-sectional underperformance.",
        expression="-cs_rank(ts_std(ts_beta_resid(ts_delta(close, 1) / ts_delay(close, 1), mkt_ret, 64), 48))",
    ),
    SeedFactor(
        name="cs_price_ts_rank_32",
        family="cross_sectional",
        hypothesis="Cross-sectionally extreme rolling price percentile reverts over short horizons.",
        expression="-cs_zscore(ts_rank(close, 32))",
    ),
    SeedFactor(
        name="cs_vol_neutral_rev_8",
        family="cross_sectional",
        hypothesis="2-hour return neutralized against dollar volume isolates pure liquidity-driven reversion.",
        expression="-cs_neutralize(ts_delta(close, 8) / ts_delay(close, 8), log1p(ts_mean(quote_vol, 48)))",
    ),
]
