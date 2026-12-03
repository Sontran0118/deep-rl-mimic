import unittest
from functools import partial

import numpy as np
import torch

from deepmimic.envs.mimic_env import StubMimicEnv
from deepmimic.rl.ppo import PPO, EpisodeTracker, PPOConfig
from deepmimic.rl.vec_env import SyncVecEnv

CFG = PPOConfig(batch_size=64, minibatch_size=16, epochs=2, lr_policy=1e-3, lr_value=1e-3, policy_std=0.3)


def _run(seed, iterations=2):
    torch.manual_seed(seed)
    venv = SyncVecEnv([partial(StubMimicEnv, max_episode_steps=10) for _ in range(2)])
    ppo = PPO(197, 36, CFG, seed=seed)
    tracker, obs = EpisodeTracker(2), venv.reset(seed=seed)
    logs = None
    for _ in range(iterations):
        rollout, obs, stats = ppo.collect(venv, obs, 32, tracker)
        logs = ppo.update(rollout)
    return ppo, rollout, stats, logs


class PPOTests(unittest.TestCase):
    def test_logs_and_rollout_shapes(self):
        _, rollout, stats, logs = _run(0)
        self.assertEqual(rollout["obs"].shape, (32, 2, 197))
        self.assertEqual(rollout["actions"].shape, (32, 2, 36))
        for key in ("loss/policy", "loss/value", "ppo/approx_kl", "ppo/clip_fraction",
                    "ppo/explained_variance"):
            self.assertIn(key, logs)
            self.assertTrue(np.isfinite(logs[key]))
        for key in ("episode_return", "episode_length", "reward/r_pose", "reward/step_mean"):
            self.assertIn(key, stats)
        self.assertEqual(stats["episode_length"], 10.0)

    def test_deterministic_given_seed(self):
        a, *_ = _run(3)
        b, *_ = _run(3)
        c, *_ = _run(4)
        for pa, pb in zip(a.policy.parameters(), b.policy.parameters()):
            torch.testing.assert_close(pa, pb, rtol=0, atol=0)
        self.assertFalse(all(torch.equal(pa, pc) for pa, pc in
                             zip(a.policy.parameters(), c.policy.parameters())))

    def test_separate_optimizers_and_learning_rates(self):
        ppo = PPO(197, 36, PPOConfig(lr_policy=2.5e-5, lr_value=1e-2))
        self.assertEqual(ppo.policy_opt.param_groups[0]["lr"], 2.5e-5)
        self.assertEqual(ppo.value_opt.param_groups[0]["lr"], 1e-2)
        policy_params = {id(p) for g in ppo.policy_opt.param_groups for p in g["params"]}
        value_params = {id(p) for g in ppo.value_opt.param_groups for p in g["params"]}
        self.assertFalse(policy_params & value_params)

    def test_truncated_steps_bootstrap_from_final_observation(self):
        venv = SyncVecEnv([partial(StubMimicEnv, max_episode_steps=4)])
        ppo = PPO(197, 36, CFG, seed=0)
        obs = venv.reset(seed=0)
        rollout, _, _ = ppo.collect(venv, obs, 4, EpisodeTracker(1))
        self.assertTrue(rollout["truncated"][3, 0])
        # The stored next value must be V(final obs), not V(first obs of the next episode).
        # Replay the same actions in a fresh env to recover both observations.
        venv2 = SyncVecEnv([partial(StubMimicEnv, max_episode_steps=4)])
        venv2.reset(seed=0)
        for t in range(4):
            next_obs, *_, infos = venv2.step(rollout["actions"][t])
        self.assertAlmostEqual(float(rollout["next_values"][3, 0]),
                               float(ppo.predict_value(infos[0]["final_observation"][None])[0]), places=5)
        self.assertNotAlmostEqual(float(rollout["next_values"][3, 0]),
                                  float(ppo.predict_value(next_obs)[0]), places=5)

    def test_target_kl_stops_update_early(self):
        import copy
        venv = SyncVecEnv([partial(StubMimicEnv, max_episode_steps=10) for _ in range(2)])
        fast = dict(CFG.to_dict(), lr_policy=1e-2, epochs=4)
        base = PPO(197, 36, PPOConfig(**fast), seed=0)
        rollout, _, _ = base.collect(venv, venv.reset(seed=0), 32, EpisodeTracker(2))
        # Same policy that collected the rollout, with and without the KL guard.
        unguarded, guarded = copy.deepcopy(base), copy.deepcopy(base)
        guarded.config = PPOConfig(**dict(fast, target_kl=1e-4))
        logs = unguarded.update(rollout)
        self.assertEqual(logs["ppo/epochs_completed"], 4.0)
        self.assertEqual(logs["ppo/early_stopped"], 0.0)
        logs = guarded.update(rollout)
        self.assertGreater(logs["ppo/epochs_completed"], 0.0)  # took at least one step first
        self.assertLess(logs["ppo/epochs_completed"], 4.0)
        self.assertEqual(logs["ppo/early_stopped"], 1.0)
        self.assertTrue(np.isfinite(logs["ppo/approx_kl"]))

    def test_state_dict_round_trip(self):
        ppo, *_ = _run(1, iterations=1)
        clone = PPO(197, 36, CFG, seed=99)
        clone.load_state_dict(ppo.state_dict())
        obs = np.random.default_rng(0).normal(size=(4, 197)).astype(np.float32)
        a1, _, v1 = ppo.act(obs)
        a2, _, v2 = clone.act(obs)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(v1, v2)


if __name__ == "__main__":
    unittest.main()
