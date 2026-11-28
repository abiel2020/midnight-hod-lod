"""Feature engineering. Every feature for day d is known at 00:00 NY on d; every
checkpoint feature at hour h uses only bars that started before h:00.

Optional external files in data/external/ (all are skipped if missing):
  vxn.csv       date,close                      (Cboe VXN daily close)
  events.csv    date,time,event                 (time "08:30" NY; event CPI/FOMC/NFP/...)
  earnings.csv  date,ticker,timing              (timing "bmo" or "amc")
  gamma.csv     date,call_wall,put_wall,flip,net_gex   (levels in NQ points, known before d)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

EVENT_TYPES = ["CPI", "PPI", "NFP", "FOMC", "FOMC_MINUTES", "GDP", "RETAIL"]


# ------------------------------------------------------------------ session-level series
def session_series(sess: pd.DataFrame) -> pd.DataFrame:
    """Rolling volatility measures per session (value at session d includes session d)."""
    s = sess.copy()
    prev_close = s["close"].shift(1)
    tr = np.maximum(s["high"], prev_close) - np.minimum(s["low"], prev_close)
    tr = tr.fillna(s["high"] - s["low"])
    s["tr"] = tr
    s["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    s["atr5"] = tr.ewm(alpha=1 / 5, adjust=False).mean()
    s["atr50"] = tr.ewm(alpha=1 / 50, adjust=False).mean()
    s["range"] = s["high"] - s["low"]
    s["log_range"] = np.log(s["range"].clip(lower=1.0))
    s["rv5"] = s["rv"].rolling(5).mean() * np.sqrt(252)
    s["rv20"] = s["rv"].rolling(20).mean() * np.sqrt(252)
    s["har_d"] = s["log_range"]
    s["har_w"] = s["log_range"].rolling(5).mean()
    s["har_m"] = s["log_range"].rolling(22).mean()
    s["abs_ret"] = np.log(s["close"]).diff().abs()
    s["close_5"] = s["close"].shift(4)
    s["close_20"] = s["close"].shift(19)
    return s


def _week_month_opens(sess: pd.DataFrame) -> pd.DataFrame:
    idx = sess.index
    wk = idx.to_period("W-SUN")
    mo = idx.to_period("M")
    out = pd.DataFrame(index=idx)
    out["wk_open"] = sess.groupby(wk)["open"].transform("first")
    out["mo_open"] = sess.groupby(mo)["open"].transform("first")
    return out


# ------------------------------------------------------------------ external inputs
def load_external(cfg: Config) -> dict:
    ext = {}
    d = cfg.external_dir
    if (d / "vxn.csv").exists():
        v = pd.read_csv(d / "vxn.csv", parse_dates=["date"]).set_index("date")["close"].sort_index()
        ext["vxn"] = v
    if (d / "events.csv").exists():
        ext["events"] = pd.read_csv(d / "events.csv", parse_dates=["date"])
    if (d / "earnings.csv").exists():
        ext["earnings"] = pd.read_csv(d / "earnings.csv", parse_dates=["date"])
    if (d / "gamma.csv").exists():
        ext["gamma"] = pd.read_csv(d / "gamma.csv", parse_dates=["date"]).set_index("date").sort_index()
    return ext


def _third_friday(d: pd.Timestamp) -> bool:
    return d.weekday() == 4 and 15 <= d.day <= 21


# ------------------------------------------------------------------ day features
def day_features(days: pd.DataFrame, sess: pd.DataFrame, cfg: Config, ext: dict | None = None) -> pd.DataFrame:
    """Features known at 00:00 NY. Index = day date."""
    ext = ext or {}
    s = session_series(sess)
    wm = _week_month_opens(sess)
    prior = s.shift(1)  # row d holds session d-1 (the last COMPLETED session at midnight)

    f = pd.DataFrame(index=days.index)
    p = prior.reindex(days.index)
    cur = sess.reindex(days.index)          # session d: only its pre-midnight part is used
    mo = days["mopen"]
    atr = p["atr14"]
    f["atr14"] = atr
    f["log_atr"] = np.log(atr)
    f["atr_ratio"] = p["atr5"] / p["atr50"]
    f["prior_range_atr"] = p["range"] / atr
    f["rv5"] = p["rv5"]
    f["rv20"] = p["rv20"]
    f["har_d"], f["har_w"], f["har_m"] = p["har_d"], p["har_w"], p["har_m"]

    on_rng = (cur["on_high"] - cur["on_low"]).clip(lower=cfg.tick)
    f["on_range_atr"] = on_rng / atr
    f["log_on_range"] = np.log(on_rng)
    f["on_pos"] = (mo - cur["on_low"]) / on_rng
    f["gap_atr"] = (mo - p["close"]) / atr

    f["dist_pdh"] = (p["high"] - mo) / atr
    f["dist_pdl"] = (mo - p["low"]) / atr
    f["dist_vah"] = (p["vah"] - mo) / atr
    f["dist_val"] = (p["val"] - mo) / atr
    f["dist_poc"] = (p["poc"] - mo) / atr
    wmd = wm.reindex(days.index)
    f["dist_wk_open"] = (mo - wmd["wk_open"]) / atr
    f["dist_mo_open"] = (mo - wmd["mo_open"]) / atr
    f["trend5"] = (mo - p["close_5"]) / atr
    f["trend20"] = (mo - p["close_20"]) / atr

    wd = days.index.weekday
    for k, name in enumerate(["mon", "tue", "wed", "thu", "fri"]):
        f[f"wd_{name}"] = (wd == k).astype(float)
    f["opex"] = [float(_third_friday(d)) for d in days.index]
    dser = pd.Series(days.index, index=days.index)
    f["month_end"] = (dser.dt.month != dser.shift(-1).dt.month).astype(float).to_numpy()
    f["quarter_end"] = ((f["month_end"] == 1) & days.index.month.isin([3, 6, 9, 12])).astype(float)
    f["holiday_adj"] = ((dser - dser.shift(1)).dt.days > 3).astype(float).to_numpy()

    # ---- events
    if "events" in ext:
        ev = ext["events"].copy()
        ev["event"] = ev["event"].str.upper().str.replace(" ", "_")
        ev["minute"] = ev["time"].astype(str).str.slice(0, 2).astype(int) * 60 + \
            ev["time"].astype(str).str.slice(3, 5).astype(int)
        for t in EVENT_TYPES:
            dd = set(ev.loc[ev["event"] == t, "date"].dt.normalize())
            f[f"ev_{t.lower()}"] = [float(d in dd) for d in days.index]
        first = ev.groupby(ev["date"].dt.normalize())["minute"].min()
        f["ev_any"] = days.index.isin(first.index).astype(float)
        f["ev_minute"] = first.reindex(days.index).fillna(-60).to_numpy() / 60.0
    else:
        f["ev_any"] = 0.0
        f["ev_minute"] = -1.0

    # ---- earnings: reports after the prior close or before today's open
    if "earnings" in ext:
        e = ext["earnings"].copy()
        e["eff"] = e["date"].dt.normalize()
        amc = e["timing"].str.lower().eq("amc")
        nxt = pd.Series(days.index[1:], index=days.index[:-1])
        e.loc[amc, "eff"] = e.loc[amc, "eff"].map(nxt)
        cnt = e.dropna(subset=["eff"]).groupby("eff").size()
        f["n_earn"] = cnt.reindex(days.index).fillna(0).to_numpy()

    # ---- implied vol
    if "vxn" in ext:
        v = ext["vxn"]
        vv = v.reindex(days.index - pd.Timedelta(days=1), method="ffill")  # prior close
        vv.index = days.index
        f["vxn"] = vv
        f["vxn_chg"] = vv - vv.shift(1)
        f["vxn_rv"] = vv / (100 * f["rv20"]).replace(0, np.nan)

    # ---- gamma levels (already known before d)
    if "gamma" in ext:
        gm = ext["gamma"].reindex(days.index)
        f["dist_call_wall"] = (gm["call_wall"] - mo) / atr
        f["dist_put_wall"] = (mo - gm["put_wall"]) / atr
        f["dist_flip"] = (mo - gm["flip"]) / atr
        f["neg_gamma"] = (gm["net_gex"] < 0).astype(float)

    f["roll_day"] = days["roll_day"].astype(float)
    return f


# ------------------------------------------------------------------ checkpoint frame
INTRADAY_COLS = ["cp_hour", "up_so_far", "dn_so_far", "range_so_far", "ret_so_far",
                 "hrs_since_hi", "hrs_since_lo", "lon_range", "lon_swept_on_hi",
                 "lon_swept_on_lo", "ret_last", "range_used"]


def checkpoint_frame(days: pd.DataFrame, feats: pd.DataFrame, sess: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Long table: one row per (day, checkpoint hour) with features and raw targets in points."""
    cur = sess.reindex(days.index)
    atr = feats["atr14"]
    out = []
    prev_cl = days["mopen"]
    for hh in cfg.checkpoint_hours:
        r = feats.copy()
        hi, lo, cl = days[f"hi_{hh}"], days[f"lo_{hh}"], days[f"cl_{hh}"]
        r["cp_hour"] = float(hh)
        r["up_so_far"] = (hi - days["mopen"]) / atr
        r["dn_so_far"] = (days["mopen"] - lo) / atr
        r["range_so_far"] = (hi - lo) / atr
        r["ret_so_far"] = (cl - days["mopen"]) / atr
        r["hrs_since_hi"] = np.where(hi > days["mopen"], (hh * 60 - days[f"thi_{hh}"]) / 60.0, hh)
        r["hrs_since_lo"] = np.where(lo < days["mopen"], (hh * 60 - days[f"tlo_{hh}"]) / 60.0, hh)
        lr = (days[f"lonhi_{hh}"] - days[f"lonlo_{hh}"]) / atr
        r["lon_range"] = lr.fillna(0.0)
        r["lon_swept_on_hi"] = (days[f"lonhi_{hh}"] > cur["on_high"]).astype(float)
        r["lon_swept_on_lo"] = (days[f"lonlo_{hh}"] < cur["on_low"]).astype(float)
        r["ret_last"] = (cl - prev_cl) / atr
        r["range_used"] = r["range_so_far"] / (feats["prior_range_atr"].clip(lower=0.1))
        prev_cl = cl
        # raw targets (points): remaining extension beyond the high/low already made
        r["hi_now"], r["lo_now"] = hi, lo
        r["rem_up_pts"] = days["hod"] - hi
        r["rem_dn_pts"] = lo - days["lod"]
        r["hod_first"] = days["hod_first"].astype(float)
        r["mopen"] = days["mopen"]
        r["hod"], r["lod"] = days["hod"], days["lod"]
        r["half_day"] = days["half_day"]
        r["date"] = days.index
        out.append(r)
    cp = pd.concat(out, ignore_index=True)
    cp["year"] = cp["date"].dt.year
    return cp


def base_feature_cols(cp: pd.DataFrame) -> list[str]:
    exclude = {"date", "year", "hi_now", "lo_now", "rem_up_pts", "rem_dn_pts", "hod_first",
               "mopen", "hod", "lod", "half_day", "atr14", "roll_day"}
    return [c for c in cp.columns if c not in exclude]


# Features Pine can compute on its own (used for the exportable model)
PINE_FEATURES = [
    "log_atr", "atr_ratio", "prior_range_atr", "har_d", "har_w", "har_m",
    "on_range_atr", "log_on_range", "on_pos", "gap_atr", "dist_pdh", "dist_pdl",
    "dist_wk_open", "dist_mo_open", "trend5", "trend20",
    "wd_mon", "wd_tue", "wd_wed", "wd_thu", "wd_fri", "opex", "month_end", "ev_any",
] + INTRADAY_COLS
