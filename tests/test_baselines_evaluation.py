import io
import unittest
from contextlib import redirect_stdout

from mushroom_rl.baselines import (FixedScheduleController,
                                  GreedyOracleController, ThresholdController)
from mushroom_rl.cli import build_parser, format_table, main
from mushroom_rl.evaluation import (RLController, evaluate_controllers,
                                    moving_average, run_episode, summarise,
                                    train_agent)
from mushroom_rl.simulator import (COOLER, HEATER, HUMIDIFIER, VENT,
                                   MushroomRoomEnv, RoomState)
from mushroom_rl.weather import generate_weather

OBS = lambda temp, rh, co2, stage=0: (temp, rh, co2, 21.0, 65.0, stage)


class TestFixedSchedule(unittest.TestCase):
    def test_never_heats_and_cools_together(self):
        ctrl = FixedScheduleController()
        for _ in range(72):
            action = ctrl.act(OBS(22.0, 88.0, 900.0))
            self.assertFalse(action & HEATER and action & COOLER)

    def test_period_24_and_reset(self):
        ctrl = FixedScheduleController()
        first = [ctrl.act(OBS(22.0, 88.0, 900.0)) for _ in range(24)]
        second = [ctrl.act(OBS(22.0, 88.0, 900.0)) for _ in range(24)]
        self.assertEqual(first, second)
        ctrl.reset()
        self.assertEqual(ctrl.act(OBS(22.0, 88.0, 900.0)), first[0])

    def test_sensor_blind(self):
        a, b = FixedScheduleController(), FixedScheduleController()
        for _ in range(24):
            self.assertEqual(a.act(OBS(10.0, 40.0, 4000.0)),
                             b.act(OBS(35.0, 99.0, 500.0)))


class TestThreshold(unittest.TestCase):
    def test_heats_when_cold(self):
        ctrl = ThresholdController()
        self.assertTrue(ctrl.act(OBS(20.0, 88.0, 800.0)) & HEATER)

    def test_cools_when_hot(self):
        ctrl = ThresholdController()
        action = ctrl.act(OBS(30.0, 88.0, 800.0))
        self.assertTrue(action & COOLER)
        self.assertFalse(action & HEATER)

    def test_humidifies_when_dry(self):
        ctrl = ThresholdController()
        self.assertTrue(ctrl.act(OBS(25.5, 60.0, 800.0)) & HUMIDIFIER)

    def test_vents_when_co2_high(self):
        ctrl = ThresholdController()
        # Pinning stage cap is 1200 ppm.
        self.assertTrue(ctrl.act(OBS(17.0, 92.0, 2500.0, stage=1)) & VENT)

    def test_idle_when_comfortable(self):
        ctrl = ThresholdController()
        self.assertEqual(ctrl.act(OBS(25.5, 88.0, 800.0)), 0)

    def test_hysteresis_holds_until_deadband(self):
        ctrl = ThresholdController(temp_deadband=0.4)
        self.assertTrue(ctrl.act(OBS(23.5, 88.0, 800.0)) & HEATER)
        # Back inside the band (24.0) but within deadband: still heating.
        self.assertTrue(ctrl.act(OBS(24.2, 88.0, 800.0)) & HEATER)
        # Past the deadband: heater off.
        self.assertFalse(ctrl.act(OBS(24.6, 88.0, 800.0)) & HEATER)

    def test_stage_aware_bands(self):
        # 20 degC is cold for spawn run but hot for pinning.
        self.assertTrue(ThresholdController().act(OBS(20.0, 92.0, 800.0, 0))
                        & HEATER)
        self.assertTrue(ThresholdController().act(OBS(20.0, 92.0, 800.0, 1))
                        & COOLER)


class TestOracle(unittest.TestCase):
    def bind_env(self, state):
        env = MushroomRoomEnv(total_hours=48)
        w_temp, w_rh = generate_weather("mild", 48, seed=2)
        env.reset(w_temp, w_rh, seed=2, initial=state)
        return GreedyOracleController().bind(env)

    def test_unbound_oracle_raises(self):
        with self.assertRaises(RuntimeError):
            GreedyOracleController().act(OBS(25.0, 88.0, 800.0))

    def test_oracle_cools_hot_room(self):
        oracle = self.bind_env(RoomState(31.0, 88.0, 800.0))
        self.assertTrue(oracle.act(OBS(31.0, 88.0, 800.0)) & COOLER)

    def test_oracle_heats_cold_room(self):
        oracle = self.bind_env(RoomState(17.0, 88.0, 800.0))
        self.assertTrue(oracle.act(OBS(17.0, 88.0, 800.0)) & HEATER)


class TestEvaluation(unittest.TestCase):
    def test_run_episode_metric_bounds(self):
        result = run_episode(ThresholdController(), "mild", seed=10000,
                             hours=168)
        self.assertGreaterEqual(result.in_band_pct, 0.0)
        self.assertLessEqual(result.in_band_pct, 100.0)
        self.assertGreaterEqual(result.energy_kwh, 0.0)
        self.assertGreaterEqual(result.stress_hours, 0)
        self.assertGreater(result.yield_proxy, 0.0)

    def test_run_episode_deterministic(self):
        a = run_episode(ThresholdController(), "cold_dry", seed=10001,
                        hours=168)
        b = run_episode(ThresholdController(), "cold_dry", seed=10001,
                        hours=168)
        self.assertEqual(a.total_reward, b.total_reward)
        self.assertEqual(a.energy_kwh, b.energy_kwh)

    def test_trace_length(self):
        result = run_episode(FixedScheduleController(), "mild", seed=10002,
                             hours=96, keep_trace=True)
        self.assertEqual(len(result.trace["temp"]), 96)
        self.assertEqual(len(result.trace["action"]), 96)

    def test_threshold_beats_fixed_schedule_in_mild(self):
        thr = run_episode(ThresholdController(), "mild", seed=10000)
        fix = run_episode(FixedScheduleController(), "mild", seed=10000)
        self.assertGreater(thr.in_band_pct, fix.in_band_pct)
        self.assertLess(thr.energy_kwh, fix.energy_kwh)

    def test_summarise(self):
        results = [run_episode(ThresholdController(), "mild", seed=s,
                               hours=96) for s in (10000, 10001)]
        summary = summarise(results)
        self.assertEqual(summary["n_episodes"], 2)
        self.assertAlmostEqual(
            summary["energy_kwh"]["mean"],
            sum(r.energy_kwh for r in results) / 2)
        with self.assertRaises(ValueError):
            summarise([])

    def test_moving_average(self):
        self.assertEqual(list(moving_average([1, 2, 3, 4], 2)),
                         [1.5, 2.5, 3.5])
        self.assertEqual(list(moving_average([5.0], 100)), [5.0])

    def test_evaluate_controllers_structure(self):
        report = evaluate_controllers(
            {"threshold": ThresholdController()}, ["mild", "heatwave"],
            seeds=[10000], hours=96)
        self.assertIn("in_band_pct", report["mild"]["threshold"])
        self.assertEqual(len(report["_raw"][("heatwave", "threshold")]), 1)

    def test_train_agent_tiny_run(self):
        agent, history = train_agent(episodes=12, seed=1)
        self.assertEqual(len(history["episode_return"]), 12)
        self.assertLess(history["epsilon"][-1], history["epsilon"][0])
        self.assertGreater(agent.updates, 12 * 168)   # replay updates
        result = run_episode(RLController(agent), "mild", seed=10000,
                             hours=96)
        self.assertGreaterEqual(result.in_band_pct, 0.0)


class TestCLI(unittest.TestCase):
    def test_parser_defaults(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.episodes, 2000)
        self.assertEqual(args.eval_seeds, 5)
        self.assertIsNone(args.regime)

    def test_parser_regime_choice(self):
        args = build_parser().parse_args(["--regime", "heatwave",
                                          "--episodes", "10"])
        self.assertEqual(args.regime, "heatwave")
        self.assertEqual(args.episodes, 10)

    def test_format_table_mentions_untrained(self):
        report = evaluate_controllers(
            {"threshold": ThresholdController()}, ["heatwave"],
            seeds=[10000], hours=48)
        table = format_table(report, ["heatwave"])
        self.assertIn("UNTRAINED", table)
        self.assertIn("threshold", table)

    def test_main_small_run(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["--episodes", "15", "--eval-seeds", "1",
                         "--regime", "mild"])
        self.assertEqual(code, 0)
        self.assertIn("double_q_rl", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
