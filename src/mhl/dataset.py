"""Build (and cache) the modelling dataset from raw bars."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import Config
from .data_databento import load_raw_bars
from .days import back_adjust, build_days, build_sessions, to_ny
from .features import checkpoint_frame, day_features, load_external, session_series


@dataclass
class Dataset:
    days: pd.DataFrame      # one row per midnight-anchored day (targets + snapshots)
    sess: pd.DataFrame      # one row per CME session
    sess_series: pd.DataFrame
    feats: pd.DataFrame     # day-level features known at 00:00
    cp: pd.DataFrame        # one row per (day, checkpoint)


def build(cfg: Config, use_cache: bool = True) -> Dataset:
    pdir = cfg.processed_dir
    paths = {k: pdir / f"{k}.parquet" for k in ("days", "sess", "feats", "cp")}
    if use_cache and all(p.exists() for p in paths.values()):
        days, sess, feats, cp = (pd.read_parquet(paths[k]) for k in ("days", "sess", "feats", "cp"))
        return Dataset(days, sess, session_series(sess), feats, cp)

    print("loading bars ...")
    bars = load_raw_bars(cfg)
    df = back_adjust(to_ny(bars))
    print(f"  {len(df):,} bars  {df.index[0]} -> {df.index[-1]}")
    print("building sessions ...")
    sess = build_sessions(df)
    print("building days ...")
    days = build_days(df, cfg)
    days = days[days.index.isin(sess.index)]
    print(f"  {len(days):,} days")
    feats = day_features(days, sess, cfg, load_external(cfg))
    cp = checkpoint_frame(days, feats, sess, cfg)
    pdir.mkdir(parents=True, exist_ok=True)
    days.to_parquet(paths["days"])
    sess.to_parquet(paths["sess"])
    feats.to_parquet(paths["feats"])
    cp.to_parquet(paths["cp"])
    return Dataset(days, sess, session_series(sess), feats, cp)
