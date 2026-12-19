from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAY_START = pd.Timestamp("2026-01-01 00:00")


def _index(step_minutes: float, days: int = 1) -> pd.DatetimeIndex:
    n = int(days * 24 * 60 / step_minutes)
    return pd.date_range(DAY_START, periods=n, freq=pd.Timedelta(minutes=step_minutes))


def generate_load_profile(
    base_kw: float = 800.0,
    daily_swing_kw: float = 150.0,
    noise_kw: float = 15.0,
    n_bursts: int = 6,
    burst_kw: tuple[float, float] = (250.0, 600.0),
    burst_steps: tuple[int, int] = (1, 4),
    step_minutes: float = 5.0,
    seed: int | None = 42,
) -> pd.Series:
    """Simulated daily load of an AI data center.

    base load + slow daily swing (higher during the day) + small noise
    + GPU bursts: rectangular pulses with sudden rise and fall.
    """
    rng = np.random.default_rng(seed)
    idx = _index(step_minutes)
    n = len(idx)
    hours = np.arange(n) * step_minutes / 60.0

    # Slow daily shape: minimum around 04:00, maximum around 16:00.
    daily = daily_swing_kw * np.sin(2 * np.pi * (hours - 10.0) / 24.0)
    load = base_kw + daily + rng.normal(0.0, noise_kw, n)

    for _ in range(n_bursts):
        start = int(rng.integers(0, n))
        length = int(rng.integers(burst_steps[0], burst_steps[1] + 1))
        load[start:start + length] += rng.uniform(*burst_kw)

    return pd.Series(np.clip(load, 0.0, None), index=idx, name="load_kw")


def add_burst(load: pd.Series, start_step: int, n_steps: int, extra_kw: float) -> pd.Series:
    """Return a copy of ``load`` with a deterministic rectangular burst.

    Used by scenarios (e.g. sudden load rise above the import limit).
    """
    out = load.copy()
    out.iloc[start_step:start_step + n_steps] += extra_kw
    return out


def generate_tariff_profile(
    off_peak: float = 0.06,
    mid: float = 0.10,
    peak: float = 0.18,
    step_minutes: float = 5.0,
) -> pd.Series:
    """Simple three-level tariff: night off-peak, day mid, evening peak (17-21h)."""
    idx = _index(step_minutes)
    hour = idx.hour + idx.minute / 60.0
    price = np.where((hour < 6) | (hour >= 22), off_peak,
                     np.where((hour >= 17) & (hour < 21), peak, mid))
    return pd.Series(price, index=idx, name="price_per_kwh")


def load_profile_from_csv(path: str | Path, step_minutes: float = 5.0) -> pd.Series:
    df = pd.read_csv(path)
    if "load_kw" not in df.columns:
        raise ValueError("CSV must contain a 'load_kw' column")
    values = pd.to_numeric(df["load_kw"], errors="raise")
    if values.isna().any() or (values < 0).any():
        raise ValueError("load_kw must be non-negative numbers without gaps")
    if len(values) == 0:
        raise ValueError("CSV has no rows")
    idx = _index(step_minutes, days=1)
    if len(values) != len(idx):
        idx = pd.date_range(DAY_START, periods=len(values),
                            freq=pd.Timedelta(minutes=step_minutes))
    return pd.Series(values.to_numpy(float), index=idx, name="load_kw")
