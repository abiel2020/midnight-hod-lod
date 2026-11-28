"""Turn 1-minute bars into (a) CME sessions and (b) midnight-anchored days.

Session d  = 18:00 NY on the previous trading day -> 17:00 NY on d (CME trading date d).
Day d      = 00:00 NY -> cfg.end_hour NY on calendar date d (inside session d).
Checkpoint = the state of day d at hour h, using ONLY bars that started before h:00.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TZ, Config


def to_ny(bars: pd.DataFrame) -> pd.DataFrame:
    df = bars.copy()
    df.index = df.index.tz_convert(TZ)
    return df


def back_adjust(df: pd.DataFrame) -> pd.DataFrame:
    """Difference back-adjust a continuous series at contract switches.

    At each change of instrument_id, the gap between the new contract's first open and
    the old contract's last close is removed from all EARLIER bars. Within-day excursions
    never cross a roll (roll days are flagged and dropped), so this only matters for
    multi-day levels such as the prior-day high or weekly open.
    """
    df = df.copy()
    inst = df["instrument_id"].to_numpy()
    switch = np.flatnonzero(inst[1:] != inst[:-1]) + 1
    if len(switch) == 0:
        df["roll_adj"] = 0.0
        return df
    adj = np.zeros(len(df))
    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    for i in switch:
        gap = opens[i] - closes[i - 1]
        adj[:i] += gap
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].to_numpy() + adj
    df["roll_adj"] = adj
    return df


def session_date(idx_ny: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """CME trading date: bars at/after 18:00 belong to the next day's session."""
    shifted = idx_ny + pd.Timedelta(hours=6)
    return shifted.tz_localize(None).normalize()


def _value_area(close: np.ndarray, vol: np.ndarray, bin_size: float, pct: float = 0.70):
    if len(close) == 0 or vol.sum() <= 0:
        return np.nan, np.nan, np.nan
    bins = np.round(close / bin_size).astype(np.int64)
    lo = bins.min()
    hist = np.bincount(bins - lo, weights=vol)
    poc = int(np.argmax(hist))
    total = hist.sum()
    a, b = poc, poc
    acc = hist[poc]
    while acc < pct * total and (a > 0 or b < len(hist) - 1):
        left = hist[a - 1] if a > 0 else -1.0
        right = hist[b + 1] if b < len(hist) - 1 else -1.0
        if right >= left:
            b += 1
            acc += hist[b]
        else:
            a -= 1
            acc += hist[a]
    return (b + lo) * bin_size, (a + lo) * bin_size, (poc + lo) * bin_size


def build_sessions(df_ny: pd.DataFrame) -> pd.DataFrame:
    """One row per CME session: OHLC, realized vol, value area, overnight (pre-midnight) range."""
    sd = session_date(df_ny.index)
    g = df_ny.assign(sdate=sd)
    ny_date = df_ny.index.tz_localize(None).normalize()
    g["pre_mid"] = ny_date < sd  # 18:00-23:59 part of the session
    g["lret"] = np.log(g["close"]).diff()
    g.loc[g["sdate"] != g["sdate"].shift(), "lret"] = 0.0

    agg = g.groupby("sdate").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
        inst=("instrument_id", "last"), n_bars=("close", "size"),
        rv=("lret", lambda x: float(np.sqrt((x ** 2).sum()))),
    )
    on = g[g["pre_mid"]].groupby("sdate").agg(on_high=("high", "max"), on_low=("low", "min"))
    agg = agg.join(on)

    med_px = float(g["close"].median())
    bin_size = max(0.25, round(med_px * 0.0004 / 0.25) * 0.25)
    va = {}
    for sdate, s in g.groupby("sdate"):
        # relative bin so 2010 (~2,000) and 2026 (~26,000) profiles have similar resolution
        b = max(0.25, round(float(s["close"].iloc[-1]) * 0.0004 / 0.25) * 0.25)
        va[sdate] = _value_area(s["close"].to_numpy(), s["volume"].to_numpy(float), b or bin_size)
    va = pd.DataFrame.from_dict(va, orient="index", columns=["vah", "val", "poc"])
    agg = agg.join(va)
    agg.index.name = "sdate"
    return agg


def build_days(df_ny: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per midnight-anchored day with HOD/LOD and checkpoint snapshots."""
    end_min = cfg.end_hour * 60
    ny_naive = df_ny.index.tz_localize(None)
    dates = ny_naive.normalize()
    minute = (ny_naive.hour * 60 + ny_naive.minute).to_numpy()
    in_win = minute < end_min
    w = df_ny[in_win]
    w_dates = dates[in_win]
    w_min = minute[in_win]

    H = w["high"].to_numpy()
    L = w["low"].to_numpy()
    O = w["open"].to_numpy()
    C = w["close"].to_numpy()
    I = w["instrument_id"].to_numpy()
    codes, uniq = pd.factorize(w_dates)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    groups = np.split(order, bounds)

    rows = []
    cps = cfg.checkpoint_hours
    lon = cfg.london_start_hour * 60
    for gi in groups:
        d = uniq[codes[gi[0]]]
        mm = w_min[gi]
        # midnight open = first trade at/after 00:00 (no trade in the 00:00 minute on thin nights)
        if mm[0] > cfg.midnight_tolerance_min:
            continue
        h, l, o, c = H[gi], L[gi], O[gi], C[gi]
        mo = o[0]
        cmax = np.maximum.accumulate(h)
        cmin = np.minimum.accumulate(l)
        ar = np.arange(len(h))
        imax = np.maximum.accumulate(np.where(h >= cmax, ar, 0))
        imin = np.maximum.accumulate(np.where(l <= cmin, ar, 0))
        hod_i = int(imax[-1])
        lod_i = int(imin[-1])
        row = {
            "date": d, "mopen": mo,
            "hod": max(mo, cmax[-1]), "lod": min(mo, cmin[-1]),
            "hod_min": int(mm[hod_i]), "lod_min": int(mm[lod_i]),
            "last_min": int(mm[-1]), "n_bars": len(gi),
            "roll_day": bool((I[gi] != I[gi][0]).any()),
        }
        lon_mask = mm >= lon
        for hh in cps:
            k = int(np.searchsorted(mm, hh * 60))  # bars strictly before hh:00
            if k == 0:
                hi, lo_, cl, tmh, tml = mo, mo, mo, 0, 0
            else:
                hi = max(mo, cmax[k - 1])
                lo_ = min(mo, cmin[k - 1])
                cl = c[k - 1]
                tmh = int(mm[imax[k - 1]]) if cmax[k - 1] >= mo else 0
                tml = int(mm[imin[k - 1]]) if cmin[k - 1] <= mo else 0
            lm = lon_mask[:k]
            lhi = h[:k][lm].max() if lm.any() else np.nan
            llo = l[:k][lm].min() if lm.any() else np.nan
            row.update({f"hi_{hh}": hi, f"lo_{hh}": lo_, f"cl_{hh}": cl,
                        f"thi_{hh}": tmh, f"tlo_{hh}": tml,
                        f"lonhi_{hh}": lhi, f"lonlo_{hh}": llo})
        rows.append(row)
    days = pd.DataFrame(rows).set_index("date").sort_index()
    # early close = last trade before 15:00 (holidays close ~13:00). Pre-2013 regular sessions
    # ended at 16:15 ET, so a 16:14 last bar is a normal full day, not a half day.
    days["half_day"] = days["last_min"] < 15 * 60
    days["hod_first"] = days["hod_min"] < days["lod_min"]
    return days
