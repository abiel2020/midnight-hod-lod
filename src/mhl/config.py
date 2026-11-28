"""Project configuration. Edit defaults here or override from the CLI."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TZ = "America/New_York"


@dataclass
class Config:
    # --- data
    dataset: str = "GLBX.MDP3"
    symbol: str = "NQ.v.0"            # continuous front month by volume
    es_symbol: str = "ES.v.0"         # optional cross-market feature
    start: str = "2010-06-06"
    end: str | None = None            # None = up to today
    data_dir: Path = Path("data")
    out_dir: Path = Path("outputs")

    # --- day definition (all NY time)
    end_hour: int = 17                # HOD/LOD window: 00:00 -> end_hour
    checkpoint_hours: tuple[int, ...] = (0, 2, 4, 6, 8, 10, 12, 14, 16)
    london_start_hour: int = 2
    midnight_tolerance_min: int = 15  # thin pre-2016 nights: use first trade within this many minutes
    drop_half_days: bool = True

    # --- contract
    point_value: float = 20.0         # NQ $ per point
    tick: float = 0.25

    # --- targets / display
    box_points: float = 50.0          # target box height
    q_lo: float = 0.10
    q_mid: float = 0.50
    q_hi: float = 0.90

    # --- validation
    first_test_year: int = 2018
    holdout_year: int = 2025          # opened once, at the very end
    aci_gamma: float = 0.005          # adaptive conformal step size

    # --- models
    l1_alpha: float = 0.001           # linear quantile regression L1 penalty
    lgbm_params: dict = field(default_factory=lambda: dict(
        n_estimators=300, learning_rate=0.03, max_depth=4, num_leaves=15,
        min_child_samples=50, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
    ))
    hmm_states: int = 3
    seed: int = 7

    @property
    def coverage(self) -> float:
        return self.q_hi - self.q_lo

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def external_dir(self) -> Path:
        return self.data_dir / "external"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"
