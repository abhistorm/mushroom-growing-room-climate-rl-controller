"""Outside-weather regimes for the mushroom growing room simulator.

Weather is synthetic: a diurnal sine wave plus AR(1) noise, parameterised
per regime.  Three regimes are used in training; ``heatwave`` is deliberately
held out of training so evaluation can probe generalisation to an untrained
regime.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WeatherRegime:
    name: str
    mean_temp_c: float
    diurnal_amp_c: float
    mean_rh_pct: float
    rh_amp_pct: float
    temp_noise_sd: float = 0.7
    rh_noise_sd: float = 4.0
    trained: bool = True


REGIMES: dict[str, WeatherRegime] = {
    "mild": WeatherRegime("mild", 21.0, 4.0, 65.0, 10.0),
    "hot_humid": WeatherRegime("hot_humid", 29.0, 3.5, 82.0, 7.0),
    "cold_dry": WeatherRegime("cold_dry", 9.0, 4.0, 42.0, 9.0),
    # Never seen during training: extreme heat, dry air.
    "heatwave": WeatherRegime("heatwave", 35.0, 4.0, 34.0, 8.0, trained=False),
}

TRAIN_REGIMES = [name for name, r in REGIMES.items() if r.trained]
UNTRAINED_REGIMES = [name for name, r in REGIMES.items() if not r.trained]


def generate_weather(regime: str, hours: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (outside_temp_c, outside_rh_pct) arrays of length ``hours``.

    Deterministic for a given (regime, hours, seed) triple.
    """
    if regime not in REGIMES:
        raise ValueError(f"unknown weather regime: {regime!r}")
    if hours <= 0:
        raise ValueError("hours must be positive")
    r = REGIMES[regime]
    rng = np.random.default_rng(seed)
    t = np.arange(hours, dtype=float)
    # Peak temperature mid-afternoon (hour 15), RH roughly anti-phased.
    phase = 2.0 * np.pi * (t - 9.0) / 24.0
    temp = r.mean_temp_c + r.diurnal_amp_c * np.sin(phase)
    rh = r.mean_rh_pct - r.rh_amp_pct * np.sin(phase)

    def ar1(sd: float, rho: float = 0.85) -> np.ndarray:
        noise = np.zeros(hours)
        eps = rng.normal(0.0, sd * np.sqrt(1.0 - rho**2), size=hours)
        for i in range(1, hours):
            noise[i] = rho * noise[i - 1] + eps[i]
        return noise

    temp = temp + ar1(r.temp_noise_sd)
    rh = np.clip(rh + ar1(r.rh_noise_sd), 5.0, 100.0)
    return temp, rh
