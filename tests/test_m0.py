import unittest

import numpy as np
import torch

from deepmimic.envs.mimic_env import StubMimicEnv
from deepmimic.rl.networks import ObservationNormalizer, PolicyNet, ValueNet


class EnvironmentContractTests(unittest.TestCase):
    def test_seed_shapes_reward_and_truncation(self):
        env = StubMimicEnv(max_episode_steps=2)
        first, info = env.reset(seed=42)
        repeat, _ = env.reset(seed=42)
        np.testing.assert_array_equal(first, repeat)
        self.assertTrue(env.observation_space.contains(first))
        self.assertEqual(set(info), {"phase", "r_pose", "r_vel", "r_ee", "r_com", "r_task", "fall"})
        action = np.full(36, 0.1, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertAlmostEqual(reward, float(np.exp(-np.dot(action, action))))
        self.assertFalse(terminated or truncated)
        self.assertAlmostEqual(obs[-1], info["phase"])
        self.assertTrue(env.step(action)[3])
        with self.assertRaises(ValueError):
            env.step(np.full(36, np.nan))


class NetworkTests(unittest.TestCase):
    def test_distribution_value_and_fixed_std(self):
        policy, value = PolicyNet(), ValueNet()
        states = torch.zeros(3, 197)
        dist = policy(states)
        self.assertEqual(dist.sample().shape, (3, 36))
        self.assertEqual(dist.log_prob(dist.sample()).shape, (3,))
        self.assertEqual(value(states).shape, (3,))
        self.assertNotIn("log_std", dict(policy.named_parameters()))
        torch.testing.assert_close(policy.log_std.exp(), torch.full((36,), 0.05))

    def test_normalizer_batch_updates_and_restore(self):
        samples = torch.tensor([[1., 3.], [3., 7.], [5., 11.]])
        normalizer = ObservationNormalizer(obs_dim=2)
        normalizer.update(samples[:1])
        normalizer.update(samples[1:])
        torch.testing.assert_close(normalizer.mean.float(), samples.mean(0))
        torch.testing.assert_close((normalizer.m2 / normalizer.count).float(), samples.var(0, unbiased=False))
        restored = ObservationNormalizer(obs_dim=2)
        restored.load_state_dict(normalizer.state_dict())
        torch.testing.assert_close(restored(samples), normalizer(samples))
        self.assertEqual(restored.count.item(), 3)


if __name__ == "__main__":
    unittest.main()
