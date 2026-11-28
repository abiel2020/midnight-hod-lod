import numpy as np
import pandas as pd
import pytest

from mhl.config import TZ, Config
from mhl.days import back_adjust, build_days, build_sessions, to_ny
from mhl.features import checkpoint_frame, day_features
from mhl.models.conformal import CQR
from mhl.synthetic import generate_bars


@pytest.fixture(scope="module")
def data():
    bars, _ = generate_bars("2022-01-03", "2022-04-29", seed=3)
    df = back_adjust(to_ny(bars))
    cfg = Config()
    sess = build_sessions(df)
    days = build_days(df, cfg)
    return cfg, df, sess, days


def test_days_are_weekdays_and_hod_lod_bracket_open(data):
    _, _, _, days = data
    assert days.index.weekday.max() <= 4
    assert (days["hod"] >= days["mopen"]).all()
    assert (days["lod"] <= days["mopen"]).all()


def test_midnight_open_is_first_bar_at_midnight(data):
    _, df, _, days = data
    d = days.index[10]
    bar = df.loc[pd.Timestamp(d).tz_localize(TZ)]
    assert days.loc[d, "mopen"] == bar["open"]


def test_hod_matches_raw_window(data):
    cfg, df, _, days = data
    d = days.index[20]
    start = pd.Timestamp(d).tz_localize(TZ)
    w = df[(df.index >= start) & (df.index < start + pd.Timedelta(hours=cfg.end_hour))]
    assert days.loc[d, "hod"] == max(w["high"].max(), w["open"].iloc[0])
    assert days.loc[d, "lod"] == min(w["low"].min(), w["open"].iloc[0])


def test_checkpoint_uses_only_earlier_bars(data):
    cfg, df, _, days = data
    d = days.index[25]
    start = pd.Timestamp(d).tz_localize(TZ)
    for h in cfg.checkpoint_hours[1:]:
        w = df[(df.index >= start) & (df.index < start + pd.Timedelta(hours=h))]
        assert days.loc[d, f"hi_{h}"] == max(w["high"].max(), days.loc[d, "mopen"])
        assert days.loc[d, f"lo_{h}"] == min(w["low"].min(), days.loc[d, "mopen"])


def test_midnight_features_ignore_future_bars(data):
    """Scrambling every bar after 00:00 on day d must not change day d's features."""
    cfg, df, sess, days = data
    d = days.index[40]
    feats = day_features(days, sess, cfg)
    df2 = df.copy()
    start = pd.Timestamp(d).tz_localize(TZ)
    m = (df2.index >= start) & (df2.index < start + pd.Timedelta(hours=17))
    for c in ("open", "high", "low", "close"):
        df2.loc[m, c] = df2.loc[m, c] * 1.05
    df2.loc[m & (df2.index == start), "open"] = df.loc[start, "open"]  # keep the midnight open itself
    sess2, days2 = build_sessions(df2), build_days(df2, cfg)
    feats2 = day_features(days2, sess2, cfg)
    cols = [c for c in feats.columns if c not in ("roll_day",)]
    pd.testing.assert_series_equal(feats.loc[d, cols], feats2.loc[d, cols], check_names=False)


def test_checkpoint_targets_nonnegative(data):
    cfg, _, sess, days = data
    cp = checkpoint_frame(days, day_features(days, sess, cfg), sess, cfg)
    assert (cp["rem_up_pts"] >= 0).all() and (cp["rem_dn_pts"] >= 0).all()


def test_cqr_hits_target_coverage():
    rng = np.random.default_rng(0)
    y = rng.exponential(1.0, 6000)
    lo, hi = np.full(6000, 0.3), np.full(6000, 1.0)   # deliberately too narrow
    cqr = CQR(alpha=0.2).calibrate(y[:3000], lo[:3000], hi[:3000])
    a, b = cqr.apply_online(y[3000:], lo[3000:], hi[3000:])
    cov = np.mean((a <= y[3000:]) & (y[3000:] <= b))
    assert 0.77 <= cov <= 0.83
