"""Training loop and controller evaluation on held-out weather seeds."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .agent import DoubleQAgent, discretise
from .baselines import GreedyOracleController
from .simulator import MushroomRoomEnv
from .weather import TRAIN_REGIMES, generate_weather

TRAIN_HOURS = 168        # 7-day crop cycle during training
EVAL_HOURS = 336         # 14-day crop cycle during evaluation


@dataclass
class EpisodeResult:
    controller: str
    regime: str
    seed: int
    total_reward: float
    in_band_pct: float
    energy_kwh: float
    stress_hours: int
    yield_proxy: float
    contamination_index: float
    trace: dict = field(default_factory=dict, repr=False)


def run_episode(controller, regime: str, seed: int, hours: int = EVAL_HOURS,
                keep_trace: bool = False) -> EpisodeResult:
    """Run one controller through one weather seed; aggregate the metrics."""
    weather_temp, weather_rh = generate_weather(regime, hours, seed)
    env = MushroomRoomEnv(total_hours=hours)
    if isinstance(controller, GreedyOracleController):
        controller.bind(env)
    if hasattr(controller, "reset"):
        controller.reset()
    obs = env.reset(weather_temp, weather_rh, seed=seed * 7919 + 13)

    reward_sum = energy = growth = contamination = 0.0
    in_band = stress = 0
    trace = {k: [] for k in ("temp", "rh", "co2", "outside_temp", "action",
                             "stage", "in_band")}
    done = False
    while not done:
        action = controller.act(obs)
        obs, reward, done, info = env.step(action)
        reward_sum += reward
        energy += info.energy_kwh
        growth += info.growth
        contamination += info.contamination
        in_band += int(info.in_band)
        stress += int(info.stress)
        if keep_trace:
            trace["temp"].append(env.state.temp_c)
            trace["rh"].append(env.state.rh_pct)
            trace["co2"].append(env.state.co2_ppm)
            trace["outside_temp"].append(float(weather_temp[info.hour]))
            trace["action"].append(action)
            trace["stage"].append(info.stage_idx)
            trace["in_band"].append(info.in_band)
    return EpisodeResult(
        controller=getattr(controller, "name", type(controller).__name__),
        regime=regime, seed=seed, total_reward=reward_sum,
        in_band_pct=100.0 * in_band / hours, energy_kwh=energy,
        stress_hours=stress, yield_proxy=growth,
        contamination_index=contamination,
        trace={k: np.asarray(v, dtype=float) for k, v in trace.items()}
        if keep_trace else {},
    )


class RLController:
    """Adapter so a trained agent matches the baseline controller interface."""

    name = "double_q_rl"

    def __init__(self, agent: DoubleQAgent):
        self.agent = agent

    def reset(self):
        pass

    def act(self, obs: tuple) -> int:
        return self.agent.act(obs, explore=False)


def train_agent(episodes: int = 4000, seed: int = 42,
                alpha: float = 0.2, gamma: float = 0.93) -> tuple[DoubleQAgent, dict]:
    """Train Double Q across the three training regimes, random each episode.

    Returns the agent and a history dict with per-episode return, energy,
    in-band fraction and epsilon (for the learning-curve plot).
    """
    agent = DoubleQAgent(alpha=alpha, gamma=gamma, seed=seed)
    rng = np.random.default_rng(seed)
    # Experience replay: tabular Q is sample-hungry, so every environment
    # transition is also replayed a few times from a ring buffer.
    replay: list[tuple] = []
    replay_capacity = 120_000
    replay_updates_per_step = 3
    history = {"episode_return": [], "energy_kwh": [], "in_band_pct": [],
               "epsilon": []}
    env = MushroomRoomEnv(total_hours=TRAIN_HOURS)
    for ep in range(episodes):
        agent.decay_epsilon(ep, episodes)
        frac = ep / max(episodes - 1, 1)
        agent.alpha = alpha + frac * (0.01 - alpha)
        regime = TRAIN_REGIMES[int(rng.integers(len(TRAIN_REGIMES)))]
        ep_seed = int(rng.integers(0, 1_000_000))
        w_temp, w_rh = generate_weather(regime, TRAIN_HOURS, ep_seed)
        obs = env.reset(w_temp, w_rh, seed=ep_seed)
        state = discretise(obs)
        ep_return = ep_energy = 0.0
        ep_in_band = 0
        done = False
        while not done:
            action = agent.act(obs, explore=True)
            obs, reward, done, info = env.step(action)
            next_state = discretise(obs)
            agent.update(state, action, reward, next_state, done)
            if len(replay) < replay_capacity:
                replay.append((state, action, reward, next_state, done))
            else:
                replay[int(rng.integers(replay_capacity))] = (
                    state, action, reward, next_state, done)
            for _ in range(replay_updates_per_step):
                s0, a0, r0, s1, d0 = replay[int(rng.integers(len(replay)))]
                agent.update(s0, a0, r0, s1, d0)
            state = next_state
            ep_return += reward
            ep_energy += info.energy_kwh
            ep_in_band += int(info.in_band)
        history["episode_return"].append(ep_return)
        history["energy_kwh"].append(ep_energy)
        history["in_band_pct"].append(100.0 * ep_in_band / TRAIN_HOURS)
        history["epsilon"].append(agent.epsilon)
    return agent, history


def summarise(results: list[EpisodeResult]) -> dict:
    """Mean +/- sd of every metric over a list of episode results."""
    if not results:
        raise ValueError("no results to summarise")
    out = {"n_episodes": len(results)}
    for key in ("total_reward", "in_band_pct", "energy_kwh", "stress_hours",
                "yield_proxy", "contamination_index"):
        values = np.array([getattr(r, key) for r in results], dtype=float)
        out[key] = {"mean": float(values.mean()), "sd": float(values.std())}
    return out


def evaluate_controllers(controllers: dict, regimes: list[str],
                         seeds: list[int], hours: int = EVAL_HOURS) -> dict:
    """Evaluate every controller on identical (regime, seed) weather.

    Returns ``{regime: {controller_name: summary}}`` plus the raw results
    under ``"_raw"`` keyed by (regime, controller_name).
    """
    report: dict = {}
    raw: dict = {}
    for regime in regimes:
        report[regime] = {}
        for name, controller in controllers.items():
            results = [run_episode(controller, regime, s, hours=hours)
                       for s in seeds]
            report[regime][name] = summarise(results)
            raw[(regime, name)] = results
    report["_raw"] = raw
    return report


def moving_average(values, window: int = 100) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if window <= 1 or len(values) < window:
        return values.copy()
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")
