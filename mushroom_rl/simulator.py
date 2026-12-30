"""Physics-lite mushroom growing room simulator.

Hourly discrete-time dynamics for air temperature (degC), relative humidity
(%) and CO2 (ppm) in a small insulated growing room, driven by four binary
actuators: heater, cooler, humidifier and fresh-air ventilation.  The crop
moves through three growth stages, each with its own acceptable climate band
(loosely following oyster-mushroom practice):

* spawn run : warm, humid, CO2 tolerant
* pinning   : cool, very humid, low CO2
* fruiting  : mild, humid, low CO2

Everything here is a *synthetic simulation*.  Parameters are plausible
order-of-magnitude values chosen for control research, not measurements from
a real room, and the "yield proxy" is an arbitrary index, not kilograms.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# Actions: every combination of the four binary actuators (16 actions).
# Bit order: heater=1, cooler=2, humidifier=4, ventilation=8.
# --------------------------------------------------------------------------
N_ACTIONS = 16
HEATER, COOLER, HUMIDIFIER, VENT = 1, 2, 4, 8

# Electrical draw (kW) of each actuator while on for one hour.
POWER_KW = {HEATER: 2.0, COOLER: 1.8, HUMIDIFIER: 0.6, VENT: 0.4}


def action_energy_kwh(action: int) -> float:
    """Energy used by ``action`` over one hour, in kWh."""
    if not 0 <= action < N_ACTIONS:
        raise ValueError(f"action out of range: {action}")
    return sum(kw for bit, kw in POWER_KW.items() if action & bit)


def describe_action(action: int) -> str:
    names = [n for bit, n in ((HEATER, "heat"), (COOLER, "cool"),
                              (HUMIDIFIER, "humidify"), (VENT, "vent"))
             if action & bit]
    return "+".join(names) if names else "idle"


# --------------------------------------------------------------------------
# Growth stages and climate bands
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Stage:
    name: str
    temp_band: tuple[float, float]      # degC, inclusive
    rh_band: tuple[float, float]        # % RH, inclusive
    co2_max_ppm: float
    respiration_ppm_per_h: float        # CO2 produced by the crop
    transpiration_rh_per_h: float       # moisture released by the crop
    growth_rate: float                  # yield-proxy units per ideal hour

    @property
    def temp_target(self) -> float:
        return sum(self.temp_band) / 2.0

    @property
    def rh_target(self) -> float:
        return sum(self.rh_band) / 2.0


STAGES: tuple[Stage, ...] = (
    Stage("spawn_run", (24.0, 27.0), (82.0, 95.0), 5000.0, 70.0, 0.9, 0.6),
    Stage("pinning", (16.0, 18.5), (88.0, 96.0), 1200.0, 40.0, 0.7, 1.0),
    Stage("fruiting", (18.0, 21.0), (82.0, 92.0), 1500.0, 50.0, 0.8, 1.4),
)
STAGE_NAMES = [s.name for s in STAGES]


def stage_for_hour(hour: int, total_hours: int) -> int:
    """Stage index at ``hour`` of an episode of ``total_hours``.

    Spawn run takes the first 36% of the crop cycle, pinning the next 28%,
    fruiting the remainder.
    """
    frac = hour / max(total_hours, 1)
    if frac < 0.36:
        return 0
    if frac < 0.64:
        return 1
    return 2


# --------------------------------------------------------------------------
# Reward weights (per hour).  Out-of-band distance is penalised much more
# than energy, so a good controller keeps the crop in band first and saves
# energy second.
# --------------------------------------------------------------------------
W_TEMP_OUT = 2.0        # per degC outside the band
W_RH_OUT = 0.08         # per %RH outside the band
W_CO2_OUT = 0.002       # per ppm above the stage limit
W_TEMP_DEV = 0.05       # per degC from band centre (inside band too)
W_RH_DEV = 0.004        # per %RH from band centre
W_ENERGY = 0.25         # per kWh
W_STRESS = 0.5          # extra penalty for a severe-stress hour


def band_violations(temp: float, rh: float, co2: float, stage: Stage):
    """Return (temp_out, rh_out, co2_out) distances outside the stage band."""
    temp_out = max(stage.temp_band[0] - temp, 0.0, temp - stage.temp_band[1])
    rh_out = max(stage.rh_band[0] - rh, 0.0, rh - stage.rh_band[1])
    co2_out = max(0.0, co2 - stage.co2_max_ppm)
    return temp_out, rh_out, co2_out


def is_in_band(temp: float, rh: float, co2: float, stage: Stage) -> bool:
    t_out, r_out, c_out = band_violations(temp, rh, co2, stage)
    return t_out == 0.0 and r_out == 0.0 and c_out == 0.0


def is_stress_hour(temp: float, rh: float, co2: float, stage: Stage) -> bool:
    """Severe excursion: far outside any band dimension."""
    t_out, r_out, c_out = band_violations(temp, rh, co2, stage)
    return t_out > 3.0 or r_out > 12.0 or c_out > 800.0


def contamination_risk_rate(temp: float, rh: float) -> float:
    """Per-hour contamination risk increment (arbitrary index units).

    Warm, near-saturated air is where competitor moulds thrive.
    """
    if rh > 96.0 and temp > 22.0:
        return 0.02 * (rh - 96.0) * (temp - 22.0) / 4.0
    return 0.0


def compute_reward(temp: float, rh: float, co2: float, action: int,
                   stage: Stage) -> float:
    t_out, r_out, c_out = band_violations(temp, rh, co2, stage)
    reward = -(
        W_TEMP_OUT * t_out
        + W_RH_OUT * r_out
        + W_CO2_OUT * c_out
        + W_TEMP_DEV * abs(temp - stage.temp_target)
        + W_RH_DEV * abs(rh - stage.rh_target)
        + W_ENERGY * action_energy_kwh(action)
    )
    if is_stress_hour(temp, rh, co2, stage):
        reward -= W_STRESS
    return reward


def growth_increment(temp: float, rh: float, co2: float, stage: Stage) -> float:
    """Yield-proxy growth for one hour; peaks at band centre, decays outside."""
    t_out, r_out, c_out = band_violations(temp, rh, co2, stage)
    quality = np.exp(-0.35 * t_out - 0.03 * r_out - 0.0006 * c_out)
    centre_bonus = 1.0 - 0.03 * abs(temp - stage.temp_target)
    return float(stage.growth_rate * quality * max(centre_bonus, 0.5))


# --------------------------------------------------------------------------
# Room dynamics
# --------------------------------------------------------------------------
@dataclass
class RoomState:
    temp_c: float = 22.0
    rh_pct: float = 88.0
    co2_ppm: float = 900.0

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.temp_c, self.rh_pct, self.co2_ppm)


def step_dynamics(state: RoomState, action: int, outside_temp: float,
                  outside_rh: float, stage: Stage,
                  rng: np.random.Generator | None = None) -> RoomState:
    """Advance the room one hour.  Pure function (noise only via ``rng``)."""
    if not 0 <= action < N_ACTIONS:
        raise ValueError(f"action out of range: {action}")
    temp, rh, co2 = state.temp_c, state.rh_pct, state.co2_ppm

    # --- temperature -------------------------------------------------------
    d_temp = 0.05 * (outside_temp - temp)          # envelope leakage
    d_temp += 0.05                                  # equipment/crop heat
    if action & HEATER:
        d_temp += 2.0
    if action & COOLER:
        d_temp -= 2.0
    if action & HUMIDIFIER:
        d_temp -= 0.1                               # evaporative cooling
    if action & VENT:
        d_temp += 0.18 * (outside_temp - temp)      # fresh-air exchange

    # --- humidity ----------------------------------------------------------
    d_rh = 0.04 * (outside_rh - rh)
    d_rh += stage.transpiration_rh_per_h
    if action & HUMIDIFIER:
        d_rh += 7.0
    if action & HEATER:
        d_rh -= 1.6                                 # warm air holds more
    if action & COOLER:
        d_rh -= 2.2                                 # condensation on coil
    if action & VENT:
        d_rh += 0.18 * (outside_rh - rh)

    # --- CO2 ---------------------------------------------------------------
    d_co2 = stage.respiration_ppm_per_h
    d_co2 -= 0.03 * (co2 - 420.0)                   # envelope leakage
    if action & VENT:
        d_co2 -= 0.50 * (co2 - 420.0)               # fresh-air exchange

    if rng is not None:
        d_temp += rng.normal(0.0, 0.05)
        d_rh += rng.normal(0.0, 0.4)
        d_co2 += rng.normal(0.0, 8.0)

    return RoomState(
        temp_c=float(np.clip(temp + d_temp, 2.0, 42.0)),
        rh_pct=float(np.clip(rh + d_rh, 15.0, 100.0)),
        co2_ppm=float(np.clip(co2 + d_co2, 400.0, 6000.0)),
    )


@dataclass
class StepInfo:
    hour: int
    stage_idx: int
    reward: float
    energy_kwh: float
    in_band: bool
    stress: bool
    growth: float
    contamination: float


@dataclass
class MushroomRoomEnv:
    """Episodic environment: one crop cycle of ``total_hours`` hourly steps.

    The agent sees a noisy observation; metrics are computed on the true
    state.  ``weather`` is a (temp, rh) pair of arrays from
    :func:`mushroom_rl.weather.generate_weather`.
    """

    total_hours: int = 168
    sensor_noise: bool = True
    state: RoomState = field(default_factory=RoomState)
    hour: int = 0
    _weather_temp: np.ndarray | None = None
    _weather_rh: np.ndarray | None = None
    _rng: np.random.Generator | None = None

    def reset(self, weather_temp: np.ndarray, weather_rh: np.ndarray,
              seed: int = 0, initial: RoomState | None = None) -> tuple:
        if len(weather_temp) < self.total_hours or len(weather_rh) < self.total_hours:
            raise ValueError("weather arrays shorter than episode")
        self._weather_temp = np.asarray(weather_temp, dtype=float)
        self._weather_rh = np.asarray(weather_rh, dtype=float)
        self._rng = np.random.default_rng(seed)
        self.state = initial or RoomState()
        self.hour = 0
        return self.observe()

    @property
    def stage_idx(self) -> int:
        return stage_for_hour(min(self.hour, self.total_hours - 1), self.total_hours)

    @property
    def outside(self) -> tuple[float, float]:
        h = min(self.hour, self.total_hours - 1)
        return float(self._weather_temp[h]), float(self._weather_rh[h])

    def observe(self) -> tuple:
        """Noisy sensor reading: (temp, rh, co2, outside_temp, outside_rh, stage)."""
        temp, rh, co2 = self.state.as_tuple()
        if self.sensor_noise and self._rng is not None:
            temp += self._rng.normal(0.0, 0.25)
            rh += self._rng.normal(0.0, 1.5)
            co2 += self._rng.normal(0.0, 40.0)
        out_t, out_rh = self.outside
        return (float(temp), float(rh), float(co2), out_t, out_rh, self.stage_idx)

    def step(self, action: int):
        if self.hour >= self.total_hours:
            raise RuntimeError("episode finished; call reset()")
        stage = STAGES[self.stage_idx]
        out_t, out_rh = self.outside
        self.state = step_dynamics(self.state, action, out_t, out_rh, stage,
                                   rng=self._rng)
        temp, rh, co2 = self.state.as_tuple()
        info = StepInfo(
            hour=self.hour,
            stage_idx=self.stage_idx,
            reward=compute_reward(temp, rh, co2, action, stage),
            energy_kwh=action_energy_kwh(action),
            in_band=is_in_band(temp, rh, co2, stage),
            stress=is_stress_hour(temp, rh, co2, stage),
            growth=growth_increment(temp, rh, co2, stage),
            contamination=contamination_risk_rate(temp, rh),
        )
        self.hour += 1
        done = self.hour >= self.total_hours
        return self.observe(), info.reward, done, info
