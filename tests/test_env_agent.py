import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deception.env import CyberDeceptionEnv
from deception.dqn import DQNAgent


class TestEnv(unittest.TestCase):
    def test_reset_observation_shape(self):
        env = CyberDeceptionEnv(seed=0)
        obs, info = env.reset()
        self.assertEqual(obs.shape, (40,))
        self.assertEqual(obs.sum(), 2.0)  # attacker + decoy one-hots
        self.assertEqual(info["attacker"], 0)

    def test_step_returns_gym_style_tuple(self):
        env = CyberDeceptionEnv(seed=0)
        env.reset()
        obs, reward, terminated, truncated, info = env.step(3)
        self.assertEqual(obs.shape, (40,))
        self.assertIsInstance(reward, float)
        self.assertIn(info["outcome"], ("ongoing", "caught", "breach",
                                         "timeout"))

    def test_decoy_catches_attacker(self):
        # p_advance=1: attacker walks 0->1->2... decoy on node 1 catches.
        env = CyberDeceptionEnv(p_advance=1.0, seed=0)
        env.reset()
        env.attacker = 18  # one step from the target (node 19)
        env.decoy = 19     # decoy already guarding the target
        _, reward, terminated, _, info = env.step(0)  # stay
        self.assertTrue(terminated)
        self.assertEqual(reward, 10.0)
        self.assertEqual(info["outcome"], "caught")

    def test_breach_when_decoy_never_blocks(self):
        env = CyberDeceptionEnv(p_advance=1.0, seed=0)
        env.reset()
        env.decoy = 0
        outcome, reward = None, None
        for _ in range(25):
            _, reward, terminated, truncated, info = env.step(3)
            outcome = info["outcome"]
            if terminated or truncated:
                break
        self.assertEqual(outcome, "breach")
        self.assertEqual(reward, -10.0)

    def test_truncation_at_max_steps(self):
        env = CyberDeceptionEnv(max_steps=3, p_advance=0.0,
                                seed=1)
        env.reset()
        truncated = False
        for _ in range(3):
            _, _, terminated, truncated, _ = env.step(0)
            if terminated:
                break
        self.assertTrue(truncated or terminated)

    def test_deterministic_with_seed(self):
        def rollout():
            env = CyberDeceptionEnv(seed=7)
            env.reset()
            return [env.step(0)[4]["attacker"] for _ in range(5)]
        self.assertEqual(rollout(), rollout())


class TestAgent(unittest.TestCase):
    def test_act_returns_valid_action(self):
        agent = DQNAgent(obs_dim=40, n_actions=5, seed=0)
        obs = np.zeros(40, dtype=np.float32)
        for epsilon in (0.0, 1.0):
            self.assertIn(agent.act(obs, epsilon), range(5))

    def test_learn_runs_and_reduces_loss_on_fixed_batch(self):
        agent = DQNAgent(obs_dim=40, n_actions=5, batch_size=16, seed=0)
        rng = np.random.default_rng(0)
        obs = np.zeros(40, dtype=np.float32)
        obs[0] = 1.0
        for _ in range(64):
            agent.remember(obs, 2, 10.0, obs, True)
        losses = [agent.learn() for _ in range(50)]
        self.assertTrue(all(l is not None for l in losses))
        self.assertLess(losses[-1], losses[0])


if __name__ == "__main__":
    unittest.main()
