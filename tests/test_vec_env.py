import unittest
from functools import partial

import numpy as np

from deepmimic.envs.mimic_env import MimicEnv, StubMimicEnv
from deepmimic.rl.vec_env import SubprocVecEnv, SyncVecEnv


class VecEnvTests(unittest.TestCase):
    def test_autoreset_keeps_final_observation(self):
        venv = SyncVecEnv([partial(StubMimicEnv, max_episode_steps=3) for _ in range(2)])
        venv.reset(seed=0)
        actions = np.zeros((2, 36), dtype=np.float32)
        for _ in range(2):
            _, _, term, trunc, infos = venv.step(actions)
            self.assertFalse(trunc.any())
            self.assertNotIn("final_observation", infos[0])
        obs, _, term, trunc, infos = venv.step(actions)
        self.assertTrue(trunc.all())
        for i in range(2):
            self.assertEqual(infos[i]["final_observation"].shape, (197,))
            self.assertEqual(obs[i, -1], 0.0)  # new episode starts at phase 0
        venv.close()

    def test_each_worker_seeded_differently_and_reproducibly(self):
        fns = [partial(MimicEnv, use_rsi=True) for _ in range(3)]
        venv = SubprocVecEnv(fns)
        try:
            first = venv.reset(seed=7)
            self.assertEqual(len({round(float(p), 6) for p in first[:, -1]}), 3)
            np.testing.assert_array_equal(venv.reset(seed=7), first)
        finally:
            venv.close()

    def test_subprocess_matches_in_process(self):
        fns = [partial(MimicEnv, use_rsi=True) for _ in range(2)]
        rng = np.random.default_rng(0)
        actions = rng.normal(scale=0.05, size=(5, 2, 36))
        sync, sub = SyncVecEnv(fns), SubprocVecEnv(fns)
        try:
            np.testing.assert_array_equal(sync.reset(seed=3), sub.reset(seed=3))
            for a in actions:
                o1, r1, *_ = sync.step(a)
                o2, r2, *_ = sub.step(a)
                np.testing.assert_array_equal(o1, o2)
                np.testing.assert_array_equal(r1, r2)
        finally:
            sync.close()
            sub.close()


if __name__ == "__main__":
    unittest.main()
