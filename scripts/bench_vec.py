"""Measure vectorized MimicEnv throughput (#13).

Actions are the reference pose plus small noise, so episodes resemble early
training (falls and resets included). Reports environment steps per second.
"""
from __future__ import annotations

import argparse
import time
from functools import partial

import numpy as np

from deepmimic.envs.mimic_env import MimicEnv
from deepmimic.rl.vec_env import make_vec_env


def bench(n_envs: int, seconds: float, clip: str = "walk") -> float:
    venv = make_vec_env([partial(MimicEnv, clip=clip) for _ in range(n_envs)])
    rng = np.random.default_rng(0)
    try:
        venv.reset(seed=0)
        shape = (n_envs,) + venv.action_space.shape
        for _ in range(3):  # warm up
            venv.step(rng.normal(scale=0.05, size=shape))
        steps, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds:
            venv.step(rng.normal(scale=0.05, size=shape))
            steps += n_envs
        return steps / (time.perf_counter() - start)
    finally:
        venv.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-envs", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--clip", default="walk")
    args = parser.parse_args()
    print(f"{'n_envs':>6}  {'steps/s':>8}  {'per env':>8}")
    for n in args.n_envs:
        rate = bench(n, args.seconds, args.clip)
        print(f"{n:>6}  {rate:8.0f}  {rate / n:8.0f}", flush=True)


if __name__ == "__main__":
    main()
