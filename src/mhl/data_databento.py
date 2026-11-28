"""Pull NQ data from Databento (GLBX.MDP3) and cache it as yearly parquet files.

Usage (from the CLI):
    mhl cost   --start 2010-06-06            # estimate $ before pulling
    mhl fetch  --start 2010-06-06            # download ohlcv-1m, one file per year
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd

from .config import Config

OHLCV_COLS = ["instrument_id", "open", "high", "low", "close", "volume"]


def _client():
    import databento as db
    from dotenv import load_dotenv

    load_dotenv()
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        raise SystemExit("DATABENTO_API_KEY is not set. Copy .env.example to .env and add your key.")
    return db.Historical(key)


def _year_ranges(start: str, end: str | None):
    s = pd.Timestamp(start)
    e = pd.Timestamp(end) if end else pd.Timestamp(date.today())
    for y in range(s.year, e.year + 1):
        ys = max(s, pd.Timestamp(f"{y}-01-01"))
        ye = min(e, pd.Timestamp(f"{y + 1}-01-01"))
        if ys < ye:
            yield y, ys.strftime("%Y-%m-%d"), ye.strftime("%Y-%m-%d")


def estimate_cost(cfg: Config, symbol: str | None = None, schema: str = "ohlcv-1m") -> float:
    client = _client()
    end = cfg.end or date.today().strftime("%Y-%m-%d")
    cost = client.metadata.get_cost(
        dataset=cfg.dataset, schema=schema, symbols=[symbol or cfg.symbol],
        stype_in="continuous", start=cfg.start, end=end,
    )
    return float(cost)


def fetch_ohlcv(cfg: Config, symbol: str | None = None, overwrite: bool = False) -> list[Path]:
    """Download 1-minute bars for a continuous symbol, one parquet per year."""
    client = _client()
    symbol = symbol or cfg.symbol
    tag = symbol.split(".")[0].lower()
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for year, s, e in _year_ranges(cfg.start, cfg.end):
        path = cfg.raw_dir / f"{tag}_ohlcv1m_{year}.parquet"
        current_year = year == date.today().year
        if path.exists() and not overwrite and not current_year:
            print(f"  {path.name} cached")
            paths.append(path)
            continue
        print(f"  fetching {symbol} {s} -> {e}")
        data = client.timeseries.get_range(
            dataset=cfg.dataset, schema="ohlcv-1m", symbols=[symbol],
            stype_in="continuous", start=s, end=e,
        )
        df = data.to_df()
        if df.empty:
            continue
        df = df[OHLCV_COLS].copy()
        df.index.name = "ts_event"
        df.to_parquet(path)
        paths.append(path)
    return paths


def load_raw_bars(cfg: Config, tag: str = "nq") -> pd.DataFrame:
    files = sorted(cfg.raw_dir.glob(f"{tag}_ohlcv1m_*.parquet"))
    if not files:
        raise SystemExit(f"No {tag} bars in {cfg.raw_dir}. Run `mhl fetch` (or `mhl synth` for test data).")
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


# --------------------------------------------------------------------------------------
# Options (gamma) - optional, costly. Pulls definitions + daily statistics for NQ options.
# --------------------------------------------------------------------------------------
def fetch_options_stats(cfg: Config, start: str, end: str) -> Path:
    """Download NQ option definitions and daily statistics (open interest, settlement).

    Check cost first:  client.metadata.get_cost(dataset, schema="statistics", symbols=["NQ.OPT"],
    stype_in="parent", start=..., end=...). Start with a few recent years.
    """
    import databento as db

    client = _client()
    out = cfg.raw_dir / f"nq_options_{start[:4]}_{end[:4]}.parquet"
    defs = client.timeseries.get_range(
        dataset=cfg.dataset, schema="definition", symbols=["NQ.OPT"],
        stype_in="parent", start=start, end=end,
    ).to_df()
    stats = client.timeseries.get_range(
        dataset=cfg.dataset, schema="statistics", symbols=["NQ.OPT"],
        stype_in="parent", start=start, end=end,
    ).to_df()
    keep = {int(db.StatType.OPEN_INTEREST): "oi", int(db.StatType.SETTLEMENT_PRICE): "settle"}
    stats = stats[stats["stat_type"].isin(keep.keys())].copy()
    stats["field"] = stats["stat_type"].map(keep)
    stats["value"] = stats["price"].where(stats["field"] == "settle", stats["quantity"])
    stats["trade_date"] = pd.to_datetime(stats["ts_ref"], utc=True).dt.tz_convert(None).dt.normalize()
    wide = (stats.pivot_table(index=["trade_date", "instrument_id"], columns="field",
                              values="value", aggfunc="last").reset_index())
    d = defs.drop_duplicates("instrument_id", keep="last")[
        ["instrument_id", "instrument_class", "strike_price", "expiration", "underlying"]
    ]
    merged = wide.merge(d, on="instrument_id", how="left")
    merged.to_parquet(out)
    return out
