import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from deepmimic.rl.trainer import Trainer, apply_overrides, load_config, run_name

STUB = dict(skill="stubskill", env_id="stub",
            env=dict(clip="walk", use_rsi=True, use_et=False, max_episode_steps=20),
            seed=5, n_envs=2, total_steps=128, checkpoint_every=64,
            ppo=dict(batch_size=64, minibatch_size=32, epochs=1, lr_policy=1e-4, lr_value=1e-3))


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_name_and_overrides(self):
        self.assertEqual(run_name(STUB), "stubskill_rsi1_et0_seed5")
        cfg = apply_overrides(STUB, {"env.use_rsi": False, "seed": 2, "ppo.lr_value": 0.5, "n_envs": None})
        self.assertEqual(run_name(cfg), "stubskill_rsi0_et0_seed2")
        self.assertEqual(cfg["ppo"]["lr_value"], 0.5)
        self.assertEqual(cfg["n_envs"], 2)
        self.assertTrue(STUB["env"]["use_rsi"])  # original untouched

    def test_skill_configs_load(self):
        for skill in ("walk", "run", "spinkick", "backflip"):
            cfg = load_config(Path("configs") / f"{skill}.yaml")
            self.assertEqual(cfg["env"]["clip"], skill)
            self.assertEqual(run_name(cfg), f"{skill}_rsi1_et1_seed0")
            self.assertIsInstance(cfg["total_steps"], int)

    def test_train_writes_run_dir_and_resume_continues(self):
        trainer = Trainer(STUB, runs_root=self.root, log=lambda *_: None)
        run_dir = self.root / "stubskill_rsi1_et0_seed5"
        self.assertEqual(trainer.run_dir, run_dir)
        self.assertEqual(trainer.train(), 128)
        self.assertEqual(yaml.safe_load((run_dir / "config.yaml").read_text())["seed"], 5)
        self.assertTrue(any(p.name.startswith("events.out.tfevents") for p in run_dir.iterdir()))
        ckpt = torch.load(run_dir / "checkpoints" / "latest.pt", weights_only=False)
        self.assertEqual(ckpt["step"], 128)
        self.assertEqual(set(ckpt["ppo"]), {"policy", "value", "normalizer", "policy_opt",
                                            "value_opt", "torch_gen", "np_rng"})
        self.assertEqual(ckpt["config"]["env_id"], "stub")
        self.assertTrue((run_dir / "checkpoints" / "step_64.pt").exists())

        with self.assertRaises(FileExistsError):
            Trainer(STUB, runs_root=self.root, log=lambda *_: None)
        resumed = Trainer(dict(STUB, total_steps=192), runs_root=self.root, resume=True,
                          log=lambda *_: None)
        self.assertEqual(resumed.step, 128)
        torch.testing.assert_close(resumed.ppo.normalizer.count, ckpt["ppo"]["normalizer"]["count"])
        self.assertEqual(resumed.train(), 192)

    def test_resume_without_checkpoint_fails(self):
        with self.assertRaises(FileNotFoundError):
            Trainer(STUB, runs_root=self.root, resume=True, log=lambda *_: None)


if __name__ == "__main__":
    unittest.main()
