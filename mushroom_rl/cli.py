"""Command-line demo: train the agent and compare controllers.

Usage:
    python -m mushroom_rl.cli --episodes 1500 --eval-seeds 5
    python -m mushroom_rl.cli --regime heatwave
"""
from __future__ import annotations

import argparse

from .baselines import (FixedScheduleController, GreedyOracleController,
                        ThresholdController)
from .evaluation import RLController, evaluate_controllers, train_agent
from .weather import REGIMES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mushroom-rl",
        description="Train a Double Q-learning mushroom-room climate "
                    "controller and benchmark it against baselines "
                    "(synthetic simulation).")
    parser.add_argument("--episodes", type=int, default=2000,
                        help="training episodes (default 2000)")
    parser.add_argument("--eval-seeds", type=int, default=5,
                        help="held-out weather seeds per regime (default 5)")
    parser.add_argument("--regime", choices=sorted(REGIMES), default=None,
                        help="evaluate only this regime (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def format_table(report: dict, regimes: list[str]) -> str:
    lines = []
    header = (f"{'controller':<16} {'in-band %':>10} {'energy kWh':>11} "
              f"{'stress h':>9} {'yield*':>8} {'reward':>9}")
    for regime in regimes:
        lines.append(f"\nRegime: {regime}"
                     + ("" if REGIMES[regime].trained else "  (UNTRAINED)"))
        lines.append(header)
        lines.append("-" * len(header))
        for name, summary in report[regime].items():
            lines.append(
                f"{name:<16} {summary['in_band_pct']['mean']:>10.1f} "
                f"{summary['energy_kwh']['mean']:>11.1f} "
                f"{summary['stress_hours']['mean']:>9.1f} "
                f"{summary['yield_proxy']['mean']:>8.1f} "
                f"{summary['total_reward']['mean']:>9.1f}")
    lines.append("\n* yield proxy: arbitrary simulation index, not kg.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.episodes <= 0 or args.eval_seeds <= 0:
        raise SystemExit("--episodes and --eval-seeds must be positive")
    print(f"Training Double Q agent for {args.episodes} episodes "
          f"(synthetic simulation)...")
    agent, history = train_agent(episodes=args.episodes, seed=args.seed)
    print(f"Final training return (last episode): "
          f"{history['episode_return'][-1]:.1f}; "
          f"Q-table coverage {agent.visited_fraction() * 100:.1f}%")
    controllers = {
        "double_q_rl": RLController(agent),
        "threshold": ThresholdController(),
        "fixed_schedule": FixedScheduleController(),
        "greedy_oracle": GreedyOracleController(),
    }
    regimes = [args.regime] if args.regime else sorted(REGIMES)
    seeds = list(range(10_000, 10_000 + args.eval_seeds))
    report = evaluate_controllers(controllers, regimes, seeds)
    print(format_table(report, regimes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
