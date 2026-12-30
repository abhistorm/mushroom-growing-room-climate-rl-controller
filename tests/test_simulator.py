import unittest

import numpy as np

from mushroom_rl.simulator import (
    COOLER, HEATER, HUMIDIFIER, STAGES, VENT, W_ENERGY, MushroomRoomEnv,
    RoomState, action_energy_kwh, band_violations, compute_reward,
    contamination_risk_rate, describe_action, growth_increment, is_in_band,
    is_stress_hour, stage_for_hour, step_dynamics)
from mushroom_rl.weather import (REGIMES, TRAIN_REGIMES, UNTRAINED_REGIMES,
                                 generate_weather)

SPAWN, PINNING, FRUITING = STAGES


class TestWeather(unittest.TestCase):
    def test_deterministic_same_seed(self):
        a = generate_weather("mild", 72, seed=7)
        b = generate_weather("mild", 72, seed=7)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_different_seed_differs(self):
        a = generate_weather("mild", 72, seed=7)
        b = generate_weather("mild", 72, seed=8)
        self.assertFalse(np.array_equal(a[0], b[0]))

    def test_shapes_and_rh_bounds(self):
        temp, rh = generate_weather("hot_humid", 100, seed=1)
        self.assertEqual(len(temp), 100)
        self.assertTrue(np.all(rh >= 5.0) and np.all(rh <= 100.0))

    def test_unknown_regime_raises(self):
        with self.assertRaises(ValueError):
            generate_weather("tropical", 24, seed=0)

    def test_nonpositive_hours_raises(self):
        with self.assertRaises(ValueError):
            generate_weather("mild", 0, seed=0)

    def test_regime_temperature_ordering(self):
        means = {r: generate_weather(r, 336, seed=3)[0].mean()
                 for r in REGIMES}
        self.assertGreater(means["heatwave"], means["hot_humid"])
        self.assertGreater(means["hot_humid"], means["mild"])
        self.assertGreater(means["mild"], means["cold_dry"])

    def test_heatwave_is_untrained(self):
        self.assertIn("heatwave", UNTRAINED_REGIMES)
        self.assertNotIn("heatwave", TRAIN_REGIMES)
        self.assertEqual(len(TRAIN_REGIMES), 3)

    def test_diurnal_variation(self):
        temp, _ = generate_weather("mild", 240, seed=5)
        self.assertGreater(temp.max() - temp.min(), 5.0)


class TestDynamics(unittest.TestCase):
    def setUp(self):
        self.state = RoomState(22.0, 88.0, 900.0)

    def test_heater_warms(self):
        idle = step_dynamics(self.state, 0, 22.0, 88.0, SPAWN)
        heated = step_dynamics(self.state, HEATER, 22.0, 88.0, SPAWN)
        self.assertGreater(heated.temp_c, idle.temp_c + 1.5)

    def test_cooler_cools_and_dries(self):
        idle = step_dynamics(self.state, 0, 22.0, 88.0, SPAWN)
        cooled = step_dynamics(self.state, COOLER, 22.0, 88.0, SPAWN)
        self.assertLess(cooled.temp_c, idle.temp_c - 1.5)
        self.assertLess(cooled.rh_pct, idle.rh_pct)

    def test_humidifier_raises_rh(self):
        idle = step_dynamics(self.state, 0, 22.0, 88.0, SPAWN)
        humid = step_dynamics(self.state, HUMIDIFIER, 22.0, 88.0, SPAWN)
        self.assertGreater(humid.rh_pct, idle.rh_pct + 5.0)

    def test_vent_moves_temp_toward_outside(self):
        hot_out = step_dynamics(self.state, VENT, 34.0, 88.0, SPAWN)
        idle = step_dynamics(self.state, 0, 34.0, 88.0, SPAWN)
        self.assertGreater(hot_out.temp_c, idle.temp_c)
        cold_out = step_dynamics(self.state, VENT, 5.0, 88.0, SPAWN)
        idle_cold = step_dynamics(self.state, 0, 5.0, 88.0, SPAWN)
        self.assertLess(cold_out.temp_c, idle_cold.temp_c)

    def test_vent_reduces_co2(self):
        stuffy = RoomState(22.0, 88.0, 3000.0)
        vented = step_dynamics(stuffy, VENT, 22.0, 88.0, PINNING)
        idle = step_dynamics(stuffy, 0, 22.0, 88.0, PINNING)
        self.assertLess(vented.co2_ppm, idle.co2_ppm - 500.0)

    def test_co2_rises_without_ventilation(self):
        nxt = step_dynamics(RoomState(25.0, 90.0, 600.0), 0, 25.0, 90.0, SPAWN)
        self.assertGreater(nxt.co2_ppm, 600.0)

    def test_state_bounds_clamped(self):
        extreme = RoomState(41.0, 99.0, 5900.0)
        nxt = step_dynamics(extreme, HEATER | HUMIDIFIER, 40.0, 100.0, SPAWN)
        self.assertLessEqual(nxt.temp_c, 42.0)
        self.assertLessEqual(nxt.rh_pct, 100.0)
        self.assertLessEqual(nxt.co2_ppm, 6000.0)
        cold = step_dynamics(RoomState(3.0, 16.0, 410.0), COOLER, -5.0, 10.0,
                             PINNING)
        self.assertGreaterEqual(cold.temp_c, 2.0)
        self.assertGreaterEqual(cold.rh_pct, 15.0)
        self.assertGreaterEqual(cold.co2_ppm, 400.0)

    def test_invalid_action_raises(self):
        with self.assertRaises(ValueError):
            step_dynamics(self.state, 16, 22.0, 88.0, SPAWN)
        with self.assertRaises(ValueError):
            action_energy_kwh(-1)

    def test_energy_accounting(self):
        self.assertEqual(action_energy_kwh(0), 0.0)
        self.assertAlmostEqual(action_energy_kwh(HEATER), 2.0)
        self.assertAlmostEqual(
            action_energy_kwh(HEATER | COOLER | HUMIDIFIER | VENT), 4.8)

    def test_describe_action(self):
        self.assertEqual(describe_action(0), "idle")
        self.assertEqual(describe_action(HEATER | VENT), "heat+vent")


class TestStagesAndReward(unittest.TestCase):
    def test_stage_progression(self):
        self.assertEqual(stage_for_hour(0, 336), 0)
        self.assertEqual(stage_for_hour(150, 336), 1)
        self.assertEqual(stage_for_hour(335, 336), 2)

    def test_band_violations_inside_zero(self):
        self.assertEqual(band_violations(25.5, 88.0, 900.0, SPAWN),
                         (0.0, 0.0, 0.0))

    def test_band_violations_outside(self):
        t_out, r_out, c_out = band_violations(20.0, 70.0, 2000.0, PINNING)
        self.assertAlmostEqual(t_out, 1.5)          # 20 > 18.5: above band
        self.assertAlmostEqual(r_out, 18.0)
        self.assertAlmostEqual(c_out, 800.0)

    def test_in_band_requires_all_dimensions(self):
        self.assertTrue(is_in_band(17.0, 92.0, 800.0, PINNING))
        self.assertFalse(is_in_band(17.0, 92.0, 2000.0, PINNING))   # CO2
        self.assertFalse(is_in_band(17.0, 80.0, 800.0, PINNING))    # RH
        self.assertFalse(is_in_band(22.0, 92.0, 800.0, PINNING))    # temp

    def test_stress_hour(self):
        self.assertFalse(is_stress_hour(25.5, 88.0, 900.0, SPAWN))
        self.assertTrue(is_stress_hour(32.0, 88.0, 900.0, SPAWN))
        self.assertTrue(is_stress_hour(17.0, 92.0, 3000.0, PINNING))

    def test_contamination_only_warm_and_saturated(self):
        self.assertEqual(contamination_risk_rate(20.0, 99.0), 0.0)
        self.assertEqual(contamination_risk_rate(26.0, 90.0), 0.0)
        self.assertGreater(contamination_risk_rate(26.0, 99.0), 0.0)

    def test_reward_prefers_in_band(self):
        good = compute_reward(25.5, 88.5, 900.0, 0, SPAWN)
        bad = compute_reward(19.0, 70.0, 900.0, 0, SPAWN)
        self.assertGreater(good, bad)

    def test_reward_energy_penalty_exact(self):
        idle = compute_reward(25.5, 88.5, 900.0, 0, SPAWN)
        heated = compute_reward(25.5, 88.5, 900.0, HEATER, SPAWN)
        self.assertAlmostEqual(idle - heated, W_ENERGY * 2.0)

    def test_reward_monotonic_in_temp_distance(self):
        rewards = [compute_reward(t, 88.5, 900.0, 0, SPAWN)
                   for t in (25.5, 23.0, 20.0, 16.0)]
        self.assertEqual(rewards, sorted(rewards, reverse=True))

    def test_growth_peaks_near_centre(self):
        centre = growth_increment(19.5, 87.0, 800.0, FRUITING)
        cold = growth_increment(12.0, 87.0, 800.0, FRUITING)
        stuffy = growth_increment(19.5, 87.0, 4000.0, FRUITING)
        self.assertGreater(centre, cold)
        self.assertGreater(centre, stuffy)
        self.assertGreater(centre, 0.0)


class TestEnvironment(unittest.TestCase):
    def make_env(self, hours=48, seed=11):
        env = MushroomRoomEnv(total_hours=hours)
        w_temp, w_rh = generate_weather("mild", hours, seed=seed)
        obs = env.reset(w_temp, w_rh, seed=seed)
        return env, obs

    def test_reset_observation_shape(self):
        _env, obs = self.make_env()
        self.assertEqual(len(obs), 6)
        self.assertEqual(obs[5], 0)

    def test_episode_terminates(self):
        env, _obs = self.make_env(hours=24)
        done = False
        steps = 0
        while not done:
            _obs, _r, done, info = env.step(0)
            steps += 1
        self.assertEqual(steps, 24)
        self.assertEqual(info.hour, 23)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_short_weather_raises(self):
        env = MushroomRoomEnv(total_hours=100)
        with self.assertRaises(ValueError):
            env.reset(np.zeros(10), np.zeros(10))

    def test_deterministic_rollout(self):
        def rollout():
            env, _ = self.make_env()
            total = 0.0
            for h in range(48):
                _o, r, _d, _i = env.step(h % 16)
                total += r
            return total, env.state.as_tuple()
        self.assertEqual(rollout(), rollout())

    def test_step_info_consistency(self):
        env, _ = self.make_env()
        _o, reward, _d, info = env.step(HEATER | VENT)
        self.assertAlmostEqual(info.reward, reward)
        self.assertAlmostEqual(info.energy_kwh, 2.4)


if __name__ == "__main__":
    unittest.main()
