"""Config handling, run directories, logging and checkpointing around PPO (#14).

Config files (``configs/<skill>.yaml``):

    skill: walk                  # names the run directory
    env_id: mimic                # mimic | mjx (GPU) | stub | pendulum
    device: cpu                  # where the networks run: cpu | cuda | auto
    env: {...}                   # kwargs for the env (the #4 contract keys)
    seed: 0
    n_envs: 16
    total_steps: 60000000
    checkpoint_every: 1000000    # env steps between checkpoints
    ppo: {...}                   # PPOConfig fields

Run directory: ``<runs_root>/{skill}_rsi{0|1}_et{0|1}_seed{seed}/`` holding
``config.yaml`` (the resolved config), TensorBoard event files, and
``checkpoints/{latest,step_<n>}.pt``. A checkpoint stores policy, value,
observation normalizer, optimizers, RNG states, the config and the step count.
"""
from __future__ import annotations

import copy
import random
import shutil
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from deepmimic.rl.ppo import PPO, EpisodeTracker, PPOConfig, resolve_device
from deepmimic.rl.vec_env import make_vec_env


# ----- config ---------------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_by_path(config: dict, dotted: str, value):
    node = config
    *parents, leaf = dotted.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value


def apply_overrides(config: dict, overrides: dict) -> dict:
    """Return a copy with ``{"env.use_rsi": False, ...}`` applied; ``None`` values are skipped."""
    config = copy.deepcopy(config)
    for key, value in overrides.items():
        if value is not None:
            set_by_path(config, key, value)
    return config


def run_name(config: dict) -> str:
    env = config.get("env", {})
    return (f"{config.get('skill', env.get('clip', 'run'))}"
            f"_rsi{int(bool(env.get('use_rsi', True)))}"
            f"_et{int(bool(env.get('use_et', True)))}"
            f"_seed{int(config.get('seed', 0))}")


# ----- envs -----------------------------------------------------------------------
def env_factory(config: dict):
    env_id = config.get("env_id", "mimic")
    kwargs = dict(config.get("env", {}))
    if env_id == "mimic":
        from deepmimic.envs.mimic_env import MimicEnv
        return partial(MimicEnv, **kwargs)
    if env_id == "stub":
        from deepmimic.envs.mimic_env import StubMimicEnv
        return partial(StubMimicEnv, **kwargs)
    if env_id == "pendulum":
        import gymnasium as gym
        return partial(gym.make, "Pendulum-v1", **kwargs)
    raise ValueError(f"unknown env_id {env_id!r}")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----- training -------------------------------------------------------------------
class Trainer:
    def __init__(self, config: dict, runs_root: str | Path = "runs", run_dir: str | Path | None = None,
                 resume: bool = False, overwrite: bool = False, log=print):
        self.log = log
        self.run_dir = Path(run_dir) if run_dir else Path(runs_root) / run_name(config)
        self.ckpt_dir = self.run_dir / "checkpoints"
        latest = self.ckpt_dir / "latest.pt"
        state = None
        if resume:
            if not latest.exists():
                raise FileNotFoundError(f"--resume: no checkpoint at {latest}")
            state = torch.load(latest, weights_only=False, map_location="cpu")
            saved = state["config"]
            # The saved config wins; only the step budget may be extended on resume.
            saved["total_steps"] = config.get("total_steps", saved.get("total_steps"))
            config = saved
        elif self.run_dir.exists() and any(self.run_dir.iterdir()):
            if not overwrite:
                raise FileExistsError(f"{self.run_dir} exists; pass --resume or --overwrite")
            shutil.rmtree(self.run_dir)
        self.config = config
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(exist_ok=True)
        with (self.run_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        self.seed = int(config.get("seed", 0))
        seed_everything(self.seed)
        torch.set_num_threads(int(config.get("torch_threads", 1)))
        self.ppo_cfg = PPOConfig.from_dict(config.get("ppo"))
        self.n_envs = int(config.get("n_envs", 1))
        if config.get("env_id") == "mjx":
            from deepmimic.mjx.env import MjxVecEnv  # needs the optional mjx extra
            self.venv = MjxVecEnv(self.n_envs, **config.get("env", {}))
        else:
            self.venv = make_vec_env([env_factory(config)] * self.n_envs)
        obs_dim = self.venv.observation_space.shape[0]
        action_dim = self.venv.action_space.shape[0]
        self.device = resolve_device(config.get("device", "cpu"))
        self.ppo = PPO(obs_dim, action_dim, self.ppo_cfg, seed=self.seed, device=self.device)
        self.step = 0
        if state is not None:
            self.ppo.load_state_dict(state["ppo"])
            self.step = int(state["step"])
            self.log(f"Resumed {self.run_dir} at step {self.step}")

        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(str(self.run_dir))

    def save_checkpoint(self, keep: bool = False):
        state = dict(ppo=self.ppo.state_dict(), config=self.config, step=self.step)
        tmp = self.ckpt_dir / "latest.pt.tmp"
        torch.save(state, tmp)
        tmp.replace(self.ckpt_dir / "latest.pt")
        if keep:
            shutil.copyfile(self.ckpt_dir / "latest.pt", self.ckpt_dir / f"step_{self.step}.pt")

    def train(self):
        total = int(self.config.get("total_steps", 1_000_000))
        ckpt_every = int(self.config.get("checkpoint_every", 1_000_000))
        next_ckpt = (self.step // ckpt_every + 1) * ckpt_every
        tracker = EpisodeTracker(self.n_envs)
        # A resumed run starts fresh episodes; seeds are offset so it doesn't replay the first ones.
        obs = self.venv.reset(seed=self.seed * 1000 + self.step // max(self.n_envs, 1))
        try:
            while self.step < total:
                batch = min(self.ppo_cfg.batch_size, total - self.step)
                num_steps = max(1, -(-batch // self.n_envs))  # ceil
                t0 = time.perf_counter()
                rollout, obs, stats = self.ppo.collect(self.venv, obs, num_steps, tracker)
                t_collect = time.perf_counter() - t0
                logs = self.ppo.update(rollout)
                elapsed = time.perf_counter() - t0
                self.step += stats.pop("samples")
                logs.update({k: v for k, v in stats.items() if k != "episodes"})
                logs["time/steps_per_sec"] = num_steps * self.n_envs / elapsed
                logs["time/collect_fraction"] = t_collect / elapsed
                for k, v in logs.items():
                    self.writer.add_scalar(k, v, self.step)
                self.log(f"step {self.step:>10,}  return {logs.get('episode_return', float('nan')):8.2f}  "
                         f"len {logs.get('episode_length', float('nan')):6.1f}  "
                         f"r/step {logs['reward/step_mean']:.3f}  kl {logs['ppo/approx_kl']:.4f}  "
                         f"clip {logs['ppo/clip_fraction']:.2f}  ev {logs['ppo/explained_variance']:5.2f}  "
                         f"{logs['time/steps_per_sec']:6.0f} sps")
                if self.step >= next_ckpt:
                    self.save_checkpoint(keep=True)
                    next_ckpt += ckpt_every
            self.save_checkpoint()
        finally:
            self.writer.close()
            self.venv.close()
        return self.step
