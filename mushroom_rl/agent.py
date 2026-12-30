"""Tabular Double Q-learning agent, implemented from scratch with NumPy.

The continuous observation is discretised relative to the current growth
stage's targets, which lets one Q-table generalise across stages:

* temperature error vs stage target   -> 5 bins
* humidity error vs stage target      -> 5 bins
* CO2 as a fraction of the stage cap  -> 3 bins
* outside temperature vs stage target -> 3 bins (will venting help or hurt?)
* growth stage                        -> 3 values

Double Q-learning (van Hasselt, 2010) keeps two tables; each update uses one
table to pick the greedy next action and the other to value it, which curbs
the overestimation bias of vanilla Q-learning.
"""
from __future__ import annotations

import numpy as np

from .simulator import N_ACTIONS, STAGES

TEMP_ERR_EDGES = (-2.0, -0.5, 0.5, 2.0)            # -> 5 bins
RH_ERR_EDGES = (-8.0, -2.0, 2.0, 8.0)              # -> 5 bins
CO2_RATIO_EDGES = (0.85, 1.15)                     # -> 3 bins
OUTSIDE_ERR_EDGES = (-4.0, 4.0)                    # -> 3 bins
BIN_COUNTS = (5, 5, 3, 3, len(STAGES))
N_STATES = int(np.prod(BIN_COUNTS))


def _bin(value: float, edges: tuple[float, ...]) -> int:
    for i, edge in enumerate(edges):
        if value < edge:
            return i
    return len(edges)


def discretise(obs: tuple) -> int:
    """Map an observation tuple to a flat state index in [0, N_STATES)."""
    temp, rh, co2, outside_temp, _outside_rh, stage_idx = obs
    stage = STAGES[int(stage_idx)]
    bins = (
        _bin(temp - stage.temp_target, TEMP_ERR_EDGES),
        _bin(rh - stage.rh_target, RH_ERR_EDGES),
        _bin(co2 / stage.co2_max_ppm, CO2_RATIO_EDGES),
        _bin(outside_temp - stage.temp_target, OUTSIDE_ERR_EDGES),
        int(stage_idx),
    )
    idx = 0
    for b, count in zip(bins, BIN_COUNTS):
        idx = idx * count + b
    return idx


class DoubleQAgent:
    def __init__(self, alpha: float = 0.2, gamma: float = 0.90,
                 epsilon_start: float = 0.5, epsilon_end: float = 0.02,
                 q_init: float = -25.0, seed: int = 0):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon = epsilon_start
        # Pessimistic init: rewards are all <= 0, so zero-init would make
        # never-tried actions look best to the greedy policy.
        self.q_init = q_init
        self.q1 = np.full((N_STATES, N_ACTIONS), q_init)
        self.q2 = np.full((N_STATES, N_ACTIONS), q_init)
        self.rng = np.random.default_rng(seed)
        self.updates = 0

    # -- policy -------------------------------------------------------------
    def q_values(self, state: int) -> np.ndarray:
        return self.q1[state] + self.q2[state]

    def greedy_action(self, state: int) -> int:
        return int(np.argmax(self.q_values(state)))

    def act(self, obs: tuple, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return self.greedy_action(discretise(obs))

    def decay_epsilon(self, episode: int, total_episodes: int) -> float:
        """Linear epsilon decay across training; returns the new epsilon."""
        if total_episodes <= 1:
            self.epsilon = self.epsilon_end
        else:
            frac = min(max(episode / (0.6 * (total_episodes - 1)), 0.0), 1.0)
            self.epsilon = self.epsilon_start + frac * (
                self.epsilon_end - self.epsilon_start)
        return self.epsilon

    # -- learning -----------------------------------------------------------
    def update(self, state: int, action: int, reward: float,
               next_state: int, done: bool) -> float:
        """One Double Q update; returns the TD error."""
        self.updates += 1
        if self.rng.random() < 0.5:
            q, q_other = self.q1, self.q2
        else:
            q, q_other = self.q2, self.q1
        if done:
            target = reward
        else:
            best_next = int(np.argmax(q[next_state]))
            target = reward + self.gamma * q_other[next_state, best_next]
        td_error = target - q[state, action]
        q[state, action] += self.alpha * td_error
        return float(td_error)

    def visited_fraction(self) -> float:
        """Fraction of state-action pairs touched in either table."""
        touched = (self.q1 != self.q_init) | (self.q2 != self.q_init)
        return float(touched.mean())
