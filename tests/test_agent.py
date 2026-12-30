import unittest

import numpy as np

from mushroom_rl.agent import N_STATES, DoubleQAgent, discretise
from mushroom_rl.simulator import STAGES


class _StubRng:
    """Deterministic rng stub: random() always returns a fixed value."""

    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value

    def integers(self, n):
        return 0


class TestDiscretisation(unittest.TestCase):
    def test_state_index_in_range(self):
        for stage_idx, stage in enumerate(STAGES):
            for temp in (0.0, stage.temp_target, 40.0):
                for rh in (20.0, stage.rh_target, 100.0):
                    for co2 in (400.0, stage.co2_max_ppm, 6000.0):
                        obs = (temp, rh, co2, 21.0, 65.0, stage_idx)
                        idx = discretise(obs)
                        self.assertGreaterEqual(idx, 0)
                        self.assertLess(idx, N_STATES)

    def test_hotter_room_different_state(self):
        stage = STAGES[0]
        cold = discretise((stage.temp_target - 5, 88.0, 800.0, 21.0, 65.0, 0))
        hot = discretise((stage.temp_target + 5, 88.0, 800.0, 21.0, 65.0, 0))
        self.assertNotEqual(cold, hot)

    def test_stage_changes_state(self):
        obs0 = (20.0, 88.0, 800.0, 21.0, 65.0, 0)
        obs1 = (20.0, 88.0, 800.0, 21.0, 65.0, 1)
        self.assertNotEqual(discretise(obs0), discretise(obs1))

    def test_same_relative_error_same_bins_across_stages(self):
        # Observation exactly at each stage target: only the stage digit of
        # the flat index may differ.
        indices = []
        for i, stage in enumerate(STAGES):
            obs = (stage.temp_target, stage.rh_target,
                    0.5 * stage.co2_max_ppm, stage.temp_target, 65.0, i)
            indices.append(discretise(obs))
        self.assertEqual(indices[1] - indices[0], 1)
        self.assertEqual(indices[2] - indices[1], 1)


class TestAgentPolicy(unittest.TestCase):
    def test_pessimistic_initialisation(self):
        agent = DoubleQAgent(q_init=-25.0)
        self.assertTrue(np.all(agent.q1 == -25.0))
        self.assertTrue(np.all(agent.q2 == -25.0))
        self.assertEqual(agent.visited_fraction(), 0.0)

    def test_greedy_tie_breaks_to_idle(self):
        agent = DoubleQAgent()
        self.assertEqual(agent.greedy_action(0), 0)

    def test_greedy_picks_best_combined_q(self):
        agent = DoubleQAgent()
        agent.q1[10, 5] = 3.0
        agent.q2[10, 7] = 2.0
        agent.q2[10, 5] = 1.0
        self.assertEqual(agent.greedy_action(10), 5)

    def test_epsilon_decay_endpoints_and_monotonic(self):
        agent = DoubleQAgent(epsilon_start=0.5, epsilon_end=0.02)
        values = [agent.decay_epsilon(ep, 1000) for ep in range(0, 1000, 50)]
        self.assertAlmostEqual(values[0], 0.5)
        self.assertAlmostEqual(agent.decay_epsilon(999, 1000), 0.02)
        self.assertEqual(values, sorted(values, reverse=True))

    def test_explore_false_is_greedy(self):
        agent = DoubleQAgent()
        agent.epsilon = 1.0
        obs = (25.5, 88.0, 800.0, 21.0, 65.0, 0)
        agent.q1[discretise(obs), 9] = 10.0
        self.assertEqual(agent.act(obs, explore=False), 9)

    def test_explore_actions_in_range(self):
        agent = DoubleQAgent(seed=3)
        agent.epsilon = 1.0
        obs = (25.5, 88.0, 800.0, 21.0, 65.0, 0)
        actions = {agent.act(obs, explore=True) for _ in range(200)}
        self.assertTrue(actions.issubset(set(range(16))))
        self.assertGreater(len(actions), 8)


class TestDoubleQUpdate(unittest.TestCase):
    def test_terminal_update_math(self):
        agent = DoubleQAgent(alpha=0.5, gamma=0.9, q_init=0.0)
        agent.rng = _StubRng(0.1)          # forces update of q1
        agent.q1[4, 2] = 1.0
        td = agent.update(state=4, action=2, reward=3.0, next_state=9,
                          done=True)
        self.assertAlmostEqual(td, 2.0)
        self.assertAlmostEqual(agent.q1[4, 2], 2.0)
        self.assertEqual(agent.q2[4, 2], 0.0)

    def test_double_q_uses_other_table_for_value(self):
        agent = DoubleQAgent(alpha=1.0, gamma=1.0, q_init=0.0)
        agent.rng = _StubRng(0.1)          # update q1
        # q1 thinks action 3 is best next; q2 values action 3 at 5 but
        # action 6 at 100.  Double Q must use q2's value of action 3.
        agent.q1[9, 3] = 10.0
        agent.q1[9, 6] = 9.0
        agent.q2[9, 3] = 5.0
        agent.q2[9, 6] = 100.0
        agent.update(state=4, action=2, reward=1.0, next_state=9, done=False)
        self.assertAlmostEqual(agent.q1[4, 2], 1.0 + 5.0)

    def test_update_can_target_q2(self):
        agent = DoubleQAgent(alpha=1.0, gamma=0.0, q_init=0.0)
        agent.rng = _StubRng(0.9)          # forces update of q2
        agent.update(state=1, action=1, reward=-2.0, next_state=2, done=False)
        self.assertAlmostEqual(agent.q2[1, 1], -2.0)
        self.assertEqual(agent.q1[1, 1], 0.0)

    def test_visited_fraction_after_updates(self):
        agent = DoubleQAgent()
        for action in range(16):
            agent.update(0, action, -1.0, 1, done=True)
        self.assertGreater(agent.visited_fraction(), 0.0)
        self.assertLessEqual(agent.visited_fraction(), 1.0)
        self.assertEqual(agent.updates, 16)

    def test_repeated_updates_converge_to_reward(self):
        agent = DoubleQAgent(alpha=0.3, gamma=0.0, q_init=-25.0, seed=1)
        for _ in range(300):
            agent.update(0, 0, -1.0, 0, done=True)
        self.assertAlmostEqual(agent.q1[0, 0], -1.0, delta=0.05)
        self.assertAlmostEqual(agent.q2[0, 0], -1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
