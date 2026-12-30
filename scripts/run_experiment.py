"""Full experiment: train, evaluate on held-out seeds, write results + plots.

Outputs:
    results.json                 exact metrics for every controller/regime
    docs/images/climate_traces.png
    docs/images/energy_vs_inband.png
    docs/images/learning_curve.png
    docs/images/regime_breakdown.png

All data comes from the synthetic simulator in mushroom_rl/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mushroom_rl.baselines import (FixedScheduleController,
                                  GreedyOracleController, ThresholdController)
from mushroom_rl.evaluation import (RLController, evaluate_controllers,
                                    moving_average, run_episode, train_agent)
from mushroom_rl.simulator import STAGES, stage_for_hour
from mushroom_rl.weather import REGIMES

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
TRAIN_EPISODES = 8000
EVAL_SEEDS = list(range(10_000, 10_020))   # held out: never used in training
TRACE_REGIME, TRACE_SEED = "hot_humid", 10_000
COLOURS = {"double_q_rl": "#1b7837", "threshold": "#2166ac",
           "fixed_schedule": "#b2182b", "greedy_oracle": "#762a83"}


def plot_traces(controllers):
    rl = run_episode(controllers["double_q_rl"], TRACE_REGIME, TRACE_SEED,
                     keep_trace=True)
    th = run_episode(controllers["threshold"], TRACE_REGIME, TRACE_SEED,
                     keep_trace=True)
    hours = len(rl.trace["temp"])
    x = np.arange(hours) / 24.0
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    panels = [("temp", "Temperature (degC)"),
              ("rh", "Relative humidity (%)"),
              ("co2", "CO2 (ppm)")]
    for ax, (key, ylabel) in zip(axes, panels):
        # Stage band as a shaded step region.
        lo = np.empty(hours); hi = np.empty(hours)
        for h in range(hours):
            stage = STAGES[stage_for_hour(h, hours)]
            if key == "temp":
                lo[h], hi[h] = stage.temp_band
            elif key == "rh":
                lo[h], hi[h] = stage.rh_band
            else:
                lo[h], hi[h] = 400.0, stage.co2_max_ppm
        ax.fill_between(x, lo, hi, color="grey", alpha=0.18,
                        label="stage band")
        ax.plot(x, rl.trace[key], color=COLOURS["double_q_rl"], lw=1.4,
                label="Double Q RL")
        ax.plot(x, th.trace[key], color=COLOURS["threshold"], lw=1.0,
                alpha=0.8, label="threshold")
        if key == "temp":
            ax.plot(x, rl.trace["outside_temp"], color="orange", lw=0.8,
                    alpha=0.7, label="outside")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8, ncol=4)
    for boundary, label in ((0.36, "pinning"), (0.64, "fruiting")):
        for ax in axes:
            ax.axvline(boundary * hours / 24.0, color="k", ls="--", lw=0.7)
        axes[0].text(boundary * hours / 24.0 + 0.05, axes[0].get_ylim()[1],
                     label, fontsize=8, va="top")
    axes[-1].set_xlabel("Crop cycle (days) — spawn run | pinning | fruiting")
    fig.suptitle(f"Climate traces, {TRACE_REGIME} regime, held-out seed "
                 f"{TRACE_SEED} (synthetic simulation)")
    fig.tight_layout()
    fig.savefig(IMAGES / "climate_traces.png", dpi=150)
    plt.close(fig)
    return rl, th


def plot_energy_vs_inband(raw):
    fig, ax = plt.subplots(figsize=(9, 6))
    for (regime, name), results in raw.items():
        xs = [r.energy_kwh for r in results]
        ys = [r.in_band_pct for r in results]
        ax.scatter(xs, ys, s=28, alpha=0.55, color=COLOURS[name],
                   label=name if regime == "mild" else None)
    for name, colour in COLOURS.items():
        all_r = [r for (reg, n), rs in raw.items() if n == name for r in rs]
        ax.scatter([np.mean([r.energy_kwh for r in all_r])],
                   [np.mean([r.in_band_pct for r in all_r])],
                   s=260, marker="X", edgecolor="k", color=colour, zorder=5)
    ax.set_xlabel("Energy per 14-day crop cycle (kWh)")
    ax.set_ylabel("Hours fully in stage band (%)")
    ax.set_title("Energy vs climate quality, 20 held-out seeds x 4 regimes\n"
                 "(dots = episodes, X = controller mean; synthetic)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "energy_vs_inband.png", dpi=150)
    plt.close(fig)


def plot_learning_curve(history):
    returns = moving_average(history["episode_return"], 100)
    in_band = moving_average(history["in_band_pct"], 100)
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.plot(np.arange(len(returns)) + 100, returns,
             color=COLOURS["double_q_rl"], label="episode return (100-ep MA)")
    ax1.set_xlabel("Training episode")
    ax1.set_ylabel("Episode return")
    ax2 = ax1.twinx()
    ax2.plot(np.arange(len(in_band)) + 100, in_band, color="#2166ac",
             alpha=0.8, label="in-band % (100-ep MA)")
    ax2.plot([e * 100 for e in history["epsilon"]], color="grey", ls="--", lw=1,
             label="epsilon x 100")
    ax2.set_ylabel("In-band % / epsilon")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right",
               fontsize=8)
    ax1.grid(alpha=0.3)
    ax1.set_title("Double Q-learning training curve (7-day episodes, "
                  "3 training regimes; synthetic)")
    fig.tight_layout()
    fig.savefig(IMAGES / "learning_curve.png", dpi=150)
    plt.close(fig)


def plot_regime_breakdown(report, regimes):
    names = list(COLOURS)
    x = np.arange(len(regimes))
    width = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for i, name in enumerate(names):
        axes[0].bar(x + (i - 1.5) * width,
                    [report[r][name]["in_band_pct"]["mean"] for r in regimes],
                    width, color=COLOURS[name], label=name)
        axes[1].bar(x + (i - 1.5) * width,
                    [report[r][name]["energy_kwh"]["mean"] for r in regimes],
                    width, color=COLOURS[name], label=name)
    labels = [r + ("\n(untrained)" if not REGIMES[r].trained else "")
              for r in regimes]
    for ax, title, ylabel in ((axes[0], "In-band hours", "% of hours"),
                              (axes[1], "Energy use", "kWh / 14 days")):
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Per-regime results, mean of 20 held-out seeds (synthetic)")
    fig.tight_layout()
    fig.savefig(IMAGES / "regime_breakdown.png", dpi=150)
    plt.close(fig)


def main() -> int:
    IMAGES.mkdir(parents=True, exist_ok=True)
    start = time.time()
    print(f"Training {TRAIN_EPISODES} episodes...")
    agent, history = train_agent(episodes=TRAIN_EPISODES, seed=42)
    print(f"  done in {time.time() - start:.1f}s, Q coverage "
          f"{agent.visited_fraction() * 100:.1f}%, updates {agent.updates}")

    controllers = {
        "double_q_rl": RLController(agent),
        "threshold": ThresholdController(),
        "fixed_schedule": FixedScheduleController(),
        "greedy_oracle": GreedyOracleController(),
    }
    regimes = ["mild", "hot_humid", "cold_dry", "heatwave"]
    print(f"Evaluating {len(EVAL_SEEDS)} held-out seeds x {len(regimes)} regimes...")
    report = evaluate_controllers(controllers, regimes, EVAL_SEEDS)
    raw = report.pop("_raw")

    # Overall (all regimes pooled) summary per controller.
    from mushroom_rl.evaluation import summarise
    overall = {}
    for name in controllers:
        pooled = [r for (reg, n), rs in raw.items() if n == name for r in rs]
        overall[name] = summarise(pooled)
    trained_only = {}
    for name in controllers:
        pooled = [r for (reg, n), rs in raw.items()
                  if n == name and REGIMES[reg].trained for r in rs]
        trained_only[name] = summarise(pooled)

    rl_trace, th_trace = plot_traces(controllers)
    plot_energy_vs_inband(raw)
    plot_learning_curve(history)
    plot_regime_breakdown(report, regimes)

    results = {
        "simulation": "synthetic physics-lite simulator; not real-room data",
        "train_episodes": TRAIN_EPISODES,
        "train_hours_per_episode": 168,
        "eval_hours_per_episode": 336,
        "eval_seeds": EVAL_SEEDS,
        "q_table_coverage_pct": agent.visited_fraction() * 100,
        "training_return_first100_mean": float(
            np.mean(history["episode_return"][:100])),
        "training_return_last100_mean": float(
            np.mean(history["episode_return"][-100:])),
        "per_regime": report,
        "overall_all_regimes": overall,
        "overall_trained_regimes_only": trained_only,
        "trace_episode": {
            "regime": TRACE_REGIME, "seed": TRACE_SEED,
            "double_q_rl": {"in_band_pct": rl_trace.in_band_pct,
                            "energy_kwh": rl_trace.energy_kwh},
            "threshold": {"in_band_pct": th_trace.in_band_pct,
                          "energy_kwh": th_trace.energy_kwh},
        },
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))

    for scope, table in (("ALL REGIMES", overall),
                         ("TRAINED REGIMES ONLY", trained_only)):
        print(f"\n{scope}")
        for name, s in table.items():
            print(f"  {name:<16} in-band {s['in_band_pct']['mean']:6.2f}%  "
                  f"energy {s['energy_kwh']['mean']:7.1f} kWh  "
                  f"stress {s['stress_hours']['mean']:5.1f} h  "
                  f"yield* {s['yield_proxy']['mean']:6.1f}  "
                  f"contam {s['contamination_index']['mean']:.3f}  "
                  f"reward {s['total_reward']['mean']:8.1f}")
    for regime in regimes:
        print(f"\n{regime}" + ("" if REGIMES[regime].trained else " (UNTRAINED)"))
        for name, s in report[regime].items():
            print(f"  {name:<16} in-band {s['in_band_pct']['mean']:6.2f}%  "
                  f"energy {s['energy_kwh']['mean']:7.1f} kWh  "
                  f"stress {s['stress_hours']['mean']:5.1f} h  "
                  f"yield* {s['yield_proxy']['mean']:6.1f}  "
                  f"reward {s['total_reward']['mean']:8.1f}")
    print(f"\nWrote results.json and 4 plots in {time.time() - start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
