"""Async/concurrent downloader for Binance USD-M Perpetual Futures public archives.

Downloads official historical archives from https://data.binance.vision/data/futures/um/:
  - monthly/klines/{SYMBOL}/{INTERVAL}/{SYMBOL}-{INTERVAL}-{YYYY}-{MM}.zip
  - monthly/fundingRate/{SYMBOL}/{SYMBOL}-fundingRate-{YYYY}-{MM}.zip
  - daily/metrics/{SYMBOL}/{SYMBOL}-metrics-{YYYY}-{MM}-{DD}.zip  (optional OI & L/S ratios)

All CSV archives are parsed in memory and stored as strongly typed Parquet files so
downstream Polars Lazy scans run with minimal RAM and zero CSV reparsing overhead.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import io
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import httpx
import polars as pl

logger = logging.getLogger(__name__)

# Curated fallback list of liquid USDT-M perpetual contracts (covers broad cross-section
# if REST exchangeInfo is geo-blocked while data.binance.vision CDN remains reachable).
DEFAULT_UM_SYMBOLS: list[str] = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT",
    "LINKUSDT", "DOTUSDT", "TRXUSDT", "LTCUSDT", "BCHUSDT", "NEARUSDT", "ATOMUSDT", "UNIUSDT",
    "APTUSDT", "OPUSDT", "ARBUSDT", "SUIUSDT", "FILUSDT", "ICPUSDT", "INJUSDT", "ETCUSDT",
    "AAVEUSDT", "MKRUSDT", "LDOUSDT", "STXUSDT", "TIAUSDT", "SEIUSDT", "WLDUSDT", "ORDIUSDT",
    "RUNEUSDT", "FTMUSDT", "IMXUSDT", "GRTUSDT", "ALGOUSDT", "VETUSDT", "HBARUSDT", "SANDUSDT",
    "MANAUSDT", "AXSUSDT", "GALAUSDT", "CHZUSDT", "APEUSDT", "DYDXUSDT", "GMXUSDT", "SNXUSDT",
    "CRVUSDT", "COMPUSDT", "SUSHIUSDT", "1INCHUSDT", "ENSUSDT", "BLURUSDT", "CFXUSDT", "FETUSDT",
    "RNDRUSDT", "WIFUSDT", "PEPEUSDT", "FLOKIUSDT", "BONKUSDT", "SHIBUSDT", "JUPUSDT", "PYTHUSDT",
    "JTOUSDT", "ENAUSDT", "PENDLEUSDT", "TONUSDT", "NOTUSDT", "ONDOUSDT", "TAOUSDT", "RENDERUSDT",
    "EIGENUSDT", "PNUTUSDT", "POPCATUSDT", "NEIROUSDT", "STRKUSDT", "ZKUSDT", "ZROUSDT", "ARUSDT",
]

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_vol",
    "count",
    "taker_buy_vol",
    "taker_buy_quote_vol",
    "ignore",
]


@dataclass(frozen=True)
class DownloadSpec:
    url: str
    dest_path: Path
    kind: str  # "kline" | "funding" | "metrics"
    symbol: str


def iter_months(start_ym: str, end_ym: str) -> list[str]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    cur_y, cur_m = sy, sm
    months: list[str] = []
    while (cur_y, cur_m) <= (ey, em):
        months.append(f"{cur_y:04d}-{cur_m:02d}")
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return months


def iter_days(start_ym: str, end_ym: str) -> list[str]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    cur = dt.date(sy, sm, 1)
    if em == 12:
        end_exclusive = dt.date(ey + 1, 1, 1)
    else:
        end_exclusive = dt.date(ey, em + 1, 1)
    today = dt.date.today()
    if end_exclusive > today:
        end_exclusive = today
    out: list[str] = []
    while cur < end_exclusive:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += dt.timedelta(days=1)
    return out


async def fetch_active_um_symbols(
    client: httpx.AsyncClient,
    max_symbols: int = 100,
) -> list[str]:
    """Query Binance Futures exchangeInfo for active USDT-M perpetual symbols."""
    try:
        resp = await client.get(
            "https://fapi.binance.com/fapi/v1/exchangeInfo",
            timeout=15.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        symbols = [
            s["symbol"]
            for s in payload.get("symbols", [])
            if s.get("contractType") == "PERPETUAL"
            and s.get("quoteAsset") == "USDT"
            and s.get("status") == "TRADING"
        ]
        # Rank by 24h quote volume when reachable so top liquid contracts come first
        t_resp = await client.get(
            "https://fapi.binance.com/fapi/v1/ticker/24hr",
            timeout=15.0,
        )
        if t_resp.status_code == 200:
            vol_map = {
                row["symbol"]: float(row.get("quoteVolume", 0.0))
                for row in t_resp.json()
                if row.get("symbol") in symbols
            }
            symbols.sort(key=lambda sym: vol_map.get(sym, 0.0), reverse=True)
        return symbols[:max_symbols]
    except Exception as exc:
        logger.warning(
            "Could not query live exchangeInfo (%s); using curated liquid universe (%d symbols).",
            exc,
            len(DEFAULT_UM_SYMBOLS),
        )
        return DEFAULT_UM_SYMBOLS[:max_symbols]


def _extract_single_csv_bytes(zip_bytes: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise ValueError("ZIP archive contains no CSV file")
        return zf.read(csv_names[0])


def _csv_has_header(csv_bytes: bytes) -> bool:
    first_line = csv_bytes.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
    if not first_line:
        return False
    first_token = first_line.split(",", 1)[0].strip()
    return not first_token.isdigit()


def parse_kline_zip(zip_bytes: bytes, symbol: str) -> pl.DataFrame:
    csv_bytes = _extract_single_csv_bytes(zip_bytes)
    has_header = _csv_has_header(csv_bytes)
    df = pl.read_csv(
        io.BytesIO(csv_bytes),
        has_header=has_header,
        new_columns=KLINE_COLUMNS,
        infer_schema_length=0,
    )
    return (
        df.select(
            pl.lit(symbol).alias("symbol"),
            pl.col("open_time").cast(pl.Int64).alias("open_time_ms"),
            pl.from_epoch(pl.col("open_time").cast(pl.Int64), time_unit="ms").alias("timestamp"),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("quote_vol").cast(pl.Float64),
            pl.col("count").cast(pl.Float64),
            pl.col("taker_buy_vol").cast(pl.Float64),
            pl.col("taker_buy_quote_vol").cast(pl.Float64),
        )
        .unique(subset=["timestamp"], keep="last")
        .sort("timestamp")
    )


def parse_funding_zip(zip_bytes: bytes, symbol: str) -> pl.DataFrame:
    csv_bytes = _extract_single_csv_bytes(zip_bytes)
    has_header = _csv_has_header(csv_bytes)
    df = pl.read_csv(
        io.BytesIO(csv_bytes),
        has_header=has_header,
        infer_schema_length=0,
    )
    cols = df.columns
    # Binance fundingRate schema: calc_time, funding_interval_hours, last_funding_rate
    time_col = cols[0]
    rate_col = cols[-1]
    return (
        df.select(
            pl.lit(symbol).alias("symbol"),
            pl.from_epoch(pl.col(time_col).cast(pl.Int64), time_unit="ms").alias("timestamp"),
            pl.col(rate_col).cast(pl.Float64).alias("funding_rate"),
        )
        .unique(subset=["timestamp"], keep="last")
        .sort("timestamp")
    )


def parse_metrics_zip(zip_bytes: bytes, symbol: str) -> pl.DataFrame:
    csv_bytes = _extract_single_csv_bytes(zip_bytes)
    df = pl.read_csv(io.BytesIO(csv_bytes), has_header=True, infer_schema_length=0)
    # Columns typically: create_time, symbol, sum_open_interest, sum_open_interest_value, ...
    out_cols = [
        pl.lit(symbol).alias("symbol"),
        pl.col("create_time").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False).alias("timestamp"),
    ]
    if "sum_open_interest_value" in df.columns:
        out_cols.append(pl.col("sum_open_interest_value").cast(pl.Float64, strict=False).alias("oi"))
    elif "sum_open_interest" in df.columns:
        out_cols.append(pl.col("sum_open_interest").cast(pl.Float64, strict=False).alias("oi"))
    if "count_toptrader_long_short_ratio" in df.columns:
        out_cols.append(
            pl.col("count_toptrader_long_short_ratio")
            .cast(pl.Float64, strict=False)
            .alias("top_ls_ratio")
        )
    return df.select(out_cols).drop_nulls(subset=["timestamp"]).unique(subset=["timestamp"]).sort("timestamp")


async def _download_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    spec: DownloadSpec,
) -> tuple[DownloadSpec, str]:
    if spec.dest_path.exists():
        return spec, "skipped"

    async with sem:
        for attempt in range(3):
            try:
                resp = await client.get(spec.url, timeout=30.0)
                if resp.status_code == 404:
                    return spec, "not_found"
                resp.raise_for_status()
                if spec.kind == "kline":
                    df = parse_kline_zip(resp.content, spec.symbol)
                elif spec.kind == "funding":
                    df = parse_funding_zip(resp.content, spec.symbol)
                else:
                    df = parse_metrics_zip(resp.content, spec.symbol)
                spec.dest_path.parent.mkdir(parents=True, exist_ok=True)
                df.write_parquet(spec.dest_path)
                return spec, "ok"
            except Exception as exc:
                if attempt == 2:
                    logger.debug("Failed %s: %s", spec.url, exc)
                    return spec, f"error:{type(exc).__name__}"
                await asyncio.sleep(1.0 * (attempt + 1))
    return spec, "error"


async def download_binance_dataset(
    raw_dir: str | Path,
    start_month: str,
    end_month: str,
    interval: str = "15m",
    symbols: Iterable[str] | None = None,
    max_symbols: int = 80,
    include_funding: bool = True,
    include_metrics: bool = False,
    max_concurrency: int = 8,
    base_url: str = "https://data.binance.vision/data/futures/um",
    proxy: str | None = None,
) -> dict[str, int]:
    """Download Binance USD-M Futures klines (+ optional fundingRate / OI metrics) to Parquet."""
    raw_root = Path(raw_dir)
    months = iter_months(start_month, end_month)
    days = iter_days(start_month, end_month) if include_metrics else []

    client_kwargs: dict = {"follow_redirects": True, "limits": httpx.Limits(max_connections=max_concurrency * 2)}
    if proxy:
        client_kwargs["proxy"] = proxy

    # Silence per-request httpx INFO spam when downloading thousands of archives
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    async with httpx.AsyncClient(**client_kwargs) as client:
        if symbols is not None:
            sym_list = list(symbols)
        else:
            live_syms = await fetch_active_um_symbols(client, max_symbols)
            # Union curated multi-year liquid contracts with live top-volume contracts
            merged: list[str] = []
            for s in DEFAULT_UM_SYMBOLS + live_syms:
                if s not in merged:
                    merged.append(s)
            sym_list = merged[:max_symbols]
        specs: list[DownloadSpec] = []

        for sym in sym_list:
            for ym in months:
                specs.append(
                    DownloadSpec(
                        url=f"{base_url}/monthly/klines/{sym}/{interval}/{sym}-{interval}-{ym}.zip",
                        dest_path=raw_root / "klines" / sym / f"{sym}-{interval}-{ym}.parquet",
                        kind="kline",
                        symbol=sym,
                    )
                )
                if include_funding:
                    specs.append(
                        DownloadSpec(
                            url=f"{base_url}/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip",
                            dest_path=raw_root / "funding" / sym / f"{sym}-fundingRate-{ym}.parquet",
                            kind="funding",
                            symbol=sym,
                        )
                    )
            for ymd in days:
                specs.append(
                    DownloadSpec(
                        url=f"{base_url}/daily/metrics/{sym}/{sym}-metrics-{ymd}.zip",
                        dest_path=raw_root / "metrics" / sym / f"{sym}-metrics-{ymd}.parquet",
                        kind="metrics",
                        symbol=sym,
                    )
                )

        sem = asyncio.Semaphore(max_concurrency)
        total = len(specs)
        done_cnt = 0
        ok_cnt = 0
        results: list[tuple[DownloadSpec, str]] = []

        async def _tracked(spec: DownloadSpec) -> tuple[DownloadSpec, str]:
            nonlocal done_cnt, ok_cnt
            res = await _download_one(client, sem, spec)
            done_cnt += 1
            if res[1] in ("ok", "skipped"):
                ok_cnt += 1
            if done_cnt % 400 == 0 or done_cnt == total:
                logger.info("Progress: %d/%d archives processed (%d ok/cached)", done_cnt, total, ok_cnt)
            return res

        results = await asyncio.gather(*(_tracked(s) for s in specs))

    summary: dict[str, int] = {"ok": 0, "skipped": 0, "not_found": 0, "error": 0}
    for _, status in results:
        if status.startswith("error"):
            summary["error"] += 1
        else:
            summary[status] = summary.get(status, 0) + 1
    logger.info("Download finished for %d symbols: %s", len(sym_list), summary)
    return summary
