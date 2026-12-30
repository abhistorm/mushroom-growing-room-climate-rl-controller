"""Baseline controllers the RL agent is benchmarked against.

* :class:`FixedScheduleController` - timer-based, ignores sensors entirely
  (how many small grow rooms actually run).
* :class:`ThresholdController` - classic hysteresis thermostat/humidistat
  rules on the noisy sensor reading.
* :class:`GreedyOracleController` - one-step lookahead using the *true*
  dynamics and true state.  Not deployable (it peeks at the simulator), but
  a useful approximate upper bound on hourly control quality.
"""
from __future__ import annotations

from .simulator import (COOLER, HEATER, HUMIDIFIER, N_ACTIONS, STAGES, VENT,
                        RoomState, compute_reward, step_dynamics)


class FixedScheduleController:
    """Timer schedule keyed to hour of day; sensor-blind."""

    name = "fixed_schedule"

    def __init__(self):
        self.hour = 0

    def reset(self):
        self.hour = 0

    def act(self, obs: tuple) -> int:
        h = self.hour % 24
        self.hour += 1
        action = 0
        if h < 6 or h >= 21:            # heat at night
            action |= HEATER
        if 11 <= h < 17:                # cool through the afternoon
            action |= COOLER
        if h % 2 == 0:                  # humidify every other hour
            action |= HUMIDIFIER
        if h % 3 == 0:                  # fresh air every third hour
            action |= VENT
        # Never heat and cool in the same hour.
        if action & HEATER and action & COOLER:
            action &= ~COOLER
        return action


class ThresholdController:
    """Hysteresis rules on the (noisy) observation.

    Each actuator switches on when its variable crosses the stage band edge
    and off again once back inside by a small deadband, mimicking real
    thermostat/humidistat hardware.
    """

    name = "threshold"

    def __init__(self, temp_deadband: float = 0.4, rh_deadband: float = 2.0):
        self.temp_deadband = temp_deadband
        self.rh_deadband = rh_deadband
        self._heating = False
        self._cooling = False
        self._humidifying = False
        self._venting = False

    def reset(self):
        self._heating = self._cooling = False
        self._humidifying = self._venting = False

    def act(self, obs: tuple) -> int:
        temp, rh, co2, _out_t, _out_rh, stage_idx = obs
        stage = STAGES[int(stage_idx)]
        t_lo, t_hi = stage.temp_band
        r_lo, r_hi = stage.rh_band

        if temp < t_lo:
            self._heating = True
        elif temp > t_lo + self.temp_deadband:
            self._heating = False
        if temp > t_hi:
            self._cooling = True
        elif temp < t_hi - self.temp_deadband:
            self._cooling = False
        if rh < r_lo:
            self._humidifying = True
        elif rh > r_lo + self.rh_deadband:
            self._humidifying = False
        if co2 > stage.co2_max_ppm or rh > r_hi:
            self._venting = True
        elif co2 < 0.85 * stage.co2_max_ppm and rh < r_hi - self.rh_deadband:
            self._venting = False

        action = 0
        if self._heating:
            action |= HEATER
        if self._cooling:
            action |= COOLER
        if self._humidifying:
            action |= HUMIDIFIER
        if self._venting:
            action |= VENT
        if action & HEATER and action & COOLER:
            # Trust whichever side of the band we are further from.
            if temp - t_lo < t_hi - temp:
                action &= ~COOLER
            else:
                action &= ~HEATER
        return action


class GreedyOracleController:
    """One-step lookahead on the true dynamics (approximate upper bound).

    Needs the environment bound via :meth:`bind` so it can read the true
    state and outside weather; the observation argument is ignored.
    """

    name = "greedy_oracle"

    def __init__(self):
        self._env = None

    def bind(self, env):
        self._env = env
        return self

    def reset(self):
        pass

    def act(self, obs: tuple) -> int:
        if self._env is None:
            raise RuntimeError("GreedyOracleController.bind(env) required")
        env = self._env
        stage = STAGES[env.stage_idx]
        out_t, out_rh = env.outside
        best_action, best_value = 0, -float("inf")
        for action in range(N_ACTIONS):
            nxt: RoomState = step_dynamics(env.state, action, out_t, out_rh,
                                           stage, rng=None)
            value = compute_reward(nxt.temp_c, nxt.rh_pct, nxt.co2_ppm,
                                   action, stage)
            if value > best_value:
                best_action, best_value = action, value
        return best_action
