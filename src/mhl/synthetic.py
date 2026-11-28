"""Synthetic NQ-like 1-minute bars for testing the pipeline without a Databento key.

Mimics the things the pipeline must handle: CME session hours (18:00-17:00 NY,
Sunday-Friday), volatility clustering across days, a U-shaped intraday volatility
profile with spikes at 08:30 and 09:30, quarterly contract rolls with a price gap,
and occasional "event days" with larger ranges. It is NOT real market data:
model results on it say nothing about real accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TZ


def _intraday_vol_profile(minutes_from_18: np.ndarray) -> np.ndarray:
    # minutes since 18:00 NY (0..1379). NY clock hour:
    h = ((minutes_from_18 / 60.0) + 18.0) % 24.0
    base = 0.35 + 0.15 * np.exp(-((h - 3.0) ** 2) / 2.0)          # London
    base += 1.6 * np.exp(-((h - 9.6) ** 2) / 0.35)                # NY open
    base += 0.6 * np.exp(-((h - 8.55) ** 2) / 0.02)               # 08:30 data
    base += 0.5 * np.exp(-((h - 15.8) ** 2) / 0.3)                # close
    base += 0.25 * np.exp(-((h - 14.05) ** 2) / 0.02)             # 14:00 FOMC slot
    return base


def generate_bars(start: str = "2014-01-01", end: str = "2024-12-31", seed: int = 1,
                  start_price: float = 3500.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (bars, events). bars: UTC-indexed 1m OHLCV like Databento's to_df()."""
    rng = np.random.default_rng(seed)
    # trading dates (session dates) = weekdays
    sess_dates = pd.bdate_range(start, end)
    n = len(sess_dates)

    # daily vol: log-AR(1) clustering + event days
    log_sig = np.empty(n)
    log_sig[0] = np.log(0.012)
    for i in range(1, n):
        log_sig[i] = 0.97 * log_sig[i - 1] + 0.03 * np.log(0.012) + 0.18 * rng.standard_normal()
    is_event = rng.random(n) < 0.08
    event_hour = np.where(rng.random(n) < 0.75, 8.5, 14.0)
    sig = np.exp(log_sig) * np.where(is_event, 1.5, 1.0)
    drift = 0.0003

    mins = np.arange(1380)  # 18:00 .. 16:59
    prof = _intraday_vol_profile(mins)
    prof = prof / np.sqrt((prof ** 2).sum())  # so per-session variance = sig^2

    frames = []
    price = start_price
    inst = 1000
    for i, d in enumerate(sess_dates):
        # roll on 2nd Thursday of Mar/Jun/Sep/Dec (approx.) with a small gap
        if d.month in (3, 6, 9, 12) and 8 <= d.day <= 14 and d.weekday() == 3:
            inst += 1
            price *= 1.0 + 0.004  # back-month premium
        p = prof.copy()
        if is_event[i]:
            eh = event_hour[i]
            hh = ((mins / 60.0) + 18.0) % 24.0
            p = p + 3.0 * prof.max() * np.exp(-((hh - eh - 0.02) ** 2) / 0.003)
            p = p / np.sqrt((p ** 2).sum())
        rets = drift / 1380 + sig[i] * p * rng.standard_t(5, size=1380) / np.sqrt(5 / 3)
        closes = price * np.exp(np.cumsum(rets))
        opens = np.concatenate([[price], closes[:-1]])
        wig = np.abs(rng.standard_normal(1380)) * sig[i] * p * price * 0.35
        highs = np.maximum(opens, closes) + wig
        lows = np.minimum(opens, closes) - np.abs(rng.standard_normal(1380)) * sig[i] * p * price * 0.35
        tick = 0.25
        o, h, l, c = (np.round(x / tick) * tick for x in (opens, highs, lows, closes))
        h = np.maximum.reduce([h, o, c])
        l = np.minimum.reduce([l, o, c])
        vol = (rng.gamma(2.0, 50.0, 1380) * p / p.mean()).astype(int) + 1
        # session d opens 18:00 the calendar day before (Monday's opens Sunday 18:00)
        sess_open_ny = (d - pd.Timedelta(days=1)).tz_localize(None) + pd.Timedelta(hours=18)
        idx_ny = pd.date_range(sess_open_ny, periods=1380, freq="min").tz_localize(
            TZ, ambiguous="NaT", nonexistent="shift_forward")
        f = pd.DataFrame({"instrument_id": inst, "open": o, "high": h, "low": l,
                          "close": c, "volume": vol}, index=idx_ny)
        f = f[f.index.notna()]
        frames.append(f)
        price = float(c[-1])
    bars = pd.concat(frames)
    bars.index = bars.index.tz_convert("UTC")
    bars = bars[~bars.index.duplicated()]
    bars.index.name = "ts_event"

    ev = pd.DataFrame({
        "date": sess_dates[is_event].strftime("%Y-%m-%d"),
        "time": np.where(event_hour[is_event] == 8.5, "08:30", "14:00"),
        "event": np.where(event_hour[is_event] == 8.5, "CPI", "FOMC"),
    })
    return bars, ev
