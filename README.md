# Mushroom Growing Room Climate RL Controller

Tabular **Double Q-learning** (from scratch, NumPy only) controlling a
simulated mushroom growing room — heater, cooler, humidifier and fresh-air
ventilation — through the three crop stages (spawn run, pinning, fruiting),
benchmarked against a timer schedule, a hysteresis threshold controller, and
a one-step greedy oracle.

> **Honesty note:** everything here is a **synthetic simulation**. The room
> dynamics are physics-lite equations with plausible order-of-magnitude
> parameters, the weather is generated, and the "yield proxy" is an arbitrary
> index, **not kilograms of mushrooms**. No real room, sensor or crop data
> was used. The value of the project is the control/RL methodology and the
> honest comparison, not agronomic prediction.

## Results (exact, from `results.json`)

Training: 8,000 episodes × 168 hourly steps (7-day crop cycles) across three
weather regimes (mild, hot-humid, cold-dry), with experience replay
(5,376,000 Q updates, 47.5% of state-action pairs visited). Mean training
return improved from **−1224.8** (first 100 episodes) to **−80.5** (last 100).

Evaluation: 14-day crop cycles (336 h), 20 held-out weather seeds per regime
(seeds 10000–10019, never used in training), identical weather for every
controller. The **heatwave regime was never seen in training**.

### Trained regimes pooled (mild + hot-humid + cold-dry, 60 episodes each)

| Controller | In-band % | Energy (kWh) | Stress h | Yield proxy* | Contamination idx | Reward |
|---|---|---|---|---|---|---|
| **Double Q RL** | **75.05** | 216.0 | 1.1 | **322.5** | 0.309 | −106.2 |
| Threshold (hysteresis) | 71.36 | 179.2 | 1.0 | 315.1 | **0.014** | −142.2 |
| Fixed schedule | 4.51 | 548.8 | 244.8 | 76.6 | 16.669 | −5188.4 |
| Greedy oracle (peeks at simulator) | 54.13 | **151.3** | **0.7** | 317.4 | 0.172 | **−99.2** |

On the regimes it trained on, RL keeps the room fully in band **3.7 points
more** than the threshold controller and scores the best yield proxy, but
uses **~21% more energy** (216.0 vs 179.2 kWh) and runs the humidity high
during spawn run, giving it a worse contamination-risk index (0.309 vs
0.014). The oracle uses the least energy but sacrifices in-band time — it
optimises the reward, not the in-band metric.

### Per regime (mean of 20 held-out seeds)

| Regime | Controller | In-band % | Energy kWh | Stress h | Yield proxy* | Reward |
|---|---|---|---|---|---|---|
| mild | Double Q RL | 70.68 | 130.9 | 1.1 | 322.2 | −83.2 |
| mild | Threshold | **86.98** | 84.1 | 0.1 | **326.2** | −54.4 |
| mild | Greedy oracle | 70.73 | **64.4** | 0.1 | 324.6 | **−50.4** |
| hot_humid | Double Q RL | 69.90 | 216.0 | 1.6 | **321.2** | −118.9 |
| hot_humid | Threshold | **70.30** | 192.8 | 2.8 | 309.1 | −186.0 |
| hot_humid | Greedy oracle | 52.54 | **151.4** | 2.0 | 318.8 | **−105.6** |
| cold_dry | **Double Q RL** | **84.58** | 301.1 | 0.7 | **324.1** | **−116.6** |
| cold_dry | Threshold | 56.82 | 260.8 | 0.1 | 309.9 | −186.3 |
| cold_dry | Greedy oracle | 39.11 | **238.0** | **0.0** | 308.7 | −141.6 |
| heatwave (untrained) | Double Q RL | 11.95 | 395.8 | 199.3 | 152.5 | −2088.7 |
| heatwave (untrained) | **Threshold** | **48.07** | 312.7 | 7.8 | 293.0 | −330.7 |
| heatwave (untrained) | Greedy oracle | 36.34 | **284.6** | **4.8** | **294.3** | **−233.2** |

(Fixed schedule omitted per-regime for brevity: 0.0–11.9% in-band, 548.8 kWh
everywhere; full numbers in `results.json`.)

**Where RL wins:** cold-dry weather by a large margin (+27.8 points in-band
over threshold) — it learns to pre-heat and humidify together and to time
ventilation, which fixed hysteresis rules do poorly. **Where it loses:**
mild weather (threshold's deadband is already near-optimal and far cheaper),
energy everywhere, and — badly — the **untrained heatwave regime**
(11.95% in-band, 199 stress hours vs threshold's 48.07% / 7.8 h). The
discretised outside-temperature bin saturates, so the policy cannot tell a
29 °C day from a 35 °C day and vents hot air in. That generalisation failure
is reported, not hidden.

\* Yield proxy: arbitrary simulation index accumulated per hour, peaking at
band centre. Not a mass, not calibrated.

## Plots (from actual run data)

![Climate traces](docs/images/climate_traces.png)
![Energy vs in-band](docs/images/energy_vs_inband.png)
![Learning curve](docs/images/learning_curve.png)
![Regime breakdown](docs/images/regime_breakdown.png)

## How it works

**Simulator** (`mushroom_rl/simulator.py`) — hourly dynamics for temperature,
relative humidity and CO₂ with envelope leakage, crop respiration and
transpiration, actuator effects (heater 2.0 kW, cooler 1.8 kW, humidifier
0.6 kW, vent 0.4 kW) and their couplings (venting dumps humidity and drags
temperature toward outside; cooling condenses moisture; heating dries air).
Stage bands: spawn run 24–27 °C / 82–95% RH / CO₂ ≤ 5000 ppm; pinning
16–18.5 °C / 88–96% / ≤ 1200 ppm; fruiting 18–21 °C / 82–92% / ≤ 1500 ppm.
The agent sees noisy sensors; metrics use the true state. Reward penalises
out-of-band distance, deviation from band centre, energy (0.25/kWh) and
severe-stress hours.

**Weather** (`mushroom_rl/weather.py`) — diurnal sine + AR(1) noise per
regime: mild (21 °C), hot-humid (29 °C), cold-dry (9 °C) for training;
heatwave (35 °C, dry) held out entirely.

**Agent** (`mushroom_rl/agent.py`) — Double Q-learning over a discretised
state (temperature error, humidity error, CO₂ ratio, outside-temperature
error, stage → 675 states × 16 actions), ε-greedy with linear decay
0.5 → 0.02, α decay 0.2 → 0.01, γ = 0.93, pessimistic Q initialisation
(rewards are all ≤ 0, so zero-init makes untried actions look best — a real
bug caught during development), plus experience replay in the training loop.

**Baselines** (`mushroom_rl/baselines.py`) — fixed timer schedule,
hysteresis threshold controller, and a greedy one-step oracle that peeks at
the true dynamics (an approximate upper bound on reward, not deployable).

## Run it

```bash
pip install -r requirements.txt

# Quick demo: train + benchmark table
python -m mushroom_rl.cli --episodes 2000 --eval-seeds 5
python -m mushroom_rl.cli --regime heatwave

# Full experiment: writes results.json + docs/images/*.png (~2 min)
python scripts/run_experiment.py

# Tests (73)
python -m unittest discover -s tests -v
```

## Project structure

```
mushroom_rl/
  weather.py      weather regimes + generation
  simulator.py    room dynamics, stages, reward, environment
  agent.py        state discretisation + Double Q-learning
  baselines.py    fixed schedule / threshold / greedy oracle
  evaluation.py   training loop (with replay), episode metrics, aggregation
  cli.py          command-line demo
scripts/run_experiment.py   full training + evaluation + plots + results.json
tests/            73 unittest tests (dynamics, reward, agent math, baselines, CLI)
docs/images/      plots generated from run data
results.json      exact metrics behind the tables above
```

## Limitations

- Synthetic physics-lite simulator; parameters are plausible, not measured.
  Real rooms have spatial gradients, substrate moisture dynamics, actuator
  lag and faults — none modelled.
- Tabular state discretisation is coarse (outside temperature especially),
  which directly causes the heatwave failure. Function approximation
  (tile coding / DQN) and finer outside-weather features are the obvious
  next step.
- One RL training seed; evaluation variance across weather seeds is in
  `results.json` (mean ± sd) but training-seed variance is not measured.
- Yield proxy and contamination index are invented scoring functions.
- Hourly control with binary actuators; no PWM/duty-cycle modelling.

## License

MIT — see [LICENSE](LICENSE).
