"""Vectorized environments with auto-reset (#13).

Both classes share one API over ``n`` envs built from picklable factories:

    obs = venv.reset(seed)                       # (n, obs_dim)
    obs, rewards, terminated, truncated, infos = venv.step(actions)

When an env's episode ends, it is reset immediately: ``obs[i]`` is the first
observation of the new episode and ``infos[i]["final_observation"]`` holds the
last observation of the finished one (needed to bootstrap truncated episodes).
Env ``i`` is seeded with ``seed + i`` on the first reset; later resets continue
that env's own RNG stream.

``SyncVecEnv`` steps in-process (debugging, n=1); ``SubprocVecEnv`` runs one
worker process per env.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from typing import Callable, Sequence

import numpy as np


def _step_and_autoreset(env, action):
    obs, reward, terminated, truncated, info = env.step(action)
    info = dict(info)
    if terminated or truncated:
        info["final_observation"] = obs
        obs, _ = env.reset()
    return obs, reward, terminated, truncated, info


class SyncVecEnv:
    def __init__(self, env_fns: Sequence[Callable]):
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space

    def reset(self, seed: int | None = None):
        return np.stack([env.reset(seed=None if seed is None else seed + i)[0]
                         for i, env in enumerate(self.envs)])

    def step(self, actions):
        results = [_step_and_autoreset(env, a) for env, a in zip(self.envs, actions)]
        obs, rewards, terminated, truncated, infos = zip(*results)
        return (np.stack(obs), np.array(rewards, dtype=np.float64),
                np.array(terminated, dtype=bool), np.array(truncated, dtype=bool), list(infos))

    def close(self):
        for env in self.envs:
            env.close()


def _worker(remote, parent_remote, env_fn):
    parent_remote.close()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    env = env_fn()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send(_step_and_autoreset(env, data))
            elif cmd == "reset":
                remote.send(env.reset(seed=data)[0])
            elif cmd == "spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "close":
                break
            else:
                raise ValueError(f"unknown command {cmd!r}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
        remote.close()


class SubprocVecEnv:
    def __init__(self, env_fns: Sequence[Callable], start_method: str = "spawn"):
        ctx = mp.get_context(start_method)
        self.num_envs = len(env_fns)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self.processes = []
        for work_remote, remote, fn in zip(work_remotes, self.remotes, env_fns):
            p = ctx.Process(target=_worker, args=(work_remote, remote, fn), daemon=True)
            p.start()
            self.processes.append(p)
            work_remote.close()
        self.remotes[0].send(("spaces", None))
        self.observation_space, self.action_space = self.remotes[0].recv()
        self.closed = False

    def reset(self, seed: int | None = None):
        for i, remote in enumerate(self.remotes):
            remote.send(("reset", None if seed is None else seed + i))
        return np.stack([remote.recv() for remote in self.remotes])

    def step(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        obs, rewards, terminated, truncated, infos = zip(*[r.recv() for r in self.remotes])
        return (np.stack(obs), np.array(rewards, dtype=np.float64),
                np.array(terminated, dtype=bool), np.array(truncated, dtype=bool), list(infos))

    def close(self):
        if self.closed:
            return
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.processes:
            p.join(timeout=5)
        self.closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def make_vec_env(env_fns: Sequence[Callable], subprocess: bool | None = None):
    """Subprocesses when ``n > 1`` unless told otherwise."""
    if subprocess is None:
        subprocess = len(env_fns) > 1
    return SubprocVecEnv(env_fns) if subprocess else SyncVecEnv(env_fns)
