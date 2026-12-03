"""Measure MJX env throughput (control steps/s) for several batch sizes.

    python scripts/bench_mjx.py --n-envs 512 1024 2048 4096

Env-only: random actions around zero, no policy. Training speed will be
lower because of PPO updates and host<->device copies.
"""
from __future__ import annotations

import argparse
import time

import jax
import numpy as np

from deepmimic.mjx.env import MjxVecEnv


def bench(n_envs: int, steps: int, clip: str) -> float:
    venv = MjxVecEnv(n_envs, clip=clip)
    venv.reset(seed=0)
    rng = np.random.default_rng(0)
    actions = rng.normal(scale=0.05, size=(n_envs, venv.env.action_dim)).astype(np.float32)
    venv.step(actions)  # compile
    start = time.perf_counter()
    for _ in range(steps):
        venv.step(actions)
    return n_envs * steps / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-envs", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--clip", default="walk")
    args = parser.parse_args()
    print(f"JAX devices: {jax.devices()}")
    print(f"{'n_envs':>6}  {'steps/s':>9}")
    for n in args.n_envs:
        print(f"{n:>6}  {bench(n, args.steps, args.clip):9.0f}", flush=True)


if __name__ == "__main__":
    main()
