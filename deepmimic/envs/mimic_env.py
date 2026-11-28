"""The agreed-on *proposed* interface and a simulator-free test environment.

The 197 features include phase as the last element. Action components represent
joint-space PD targets (axis-angle for spherical joints, scalars for hinges).
Joint order, real limits and feature order still require the simulation team's
agreement. The placeholder has no dynamics or imitation reward.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class StubMimicEnv(gym.Env):
    """Random observations and a smooth synthetic reward for integration tests."""

    metadata = {"render_modes": []}

    def __init__(self, *, use_rsi=True, use_et=True, task_weight=0.0,
                 clip="walk", control_hz=30, max_episode_steps=300):
        if control_hz <= 0 or max_episode_steps <= 0:
            raise ValueError("control_hz and max_episode_steps must be positive")
        if not 0 <= task_weight <= 1:
            raise ValueError("task_weight must be between 0 and 1")
        self.use_rsi, self.use_et = bool(use_rsi), bool(use_et)
        self.task_weight, self.clip = float(task_weight), clip
        self.control_hz, self.max_episode_steps = control_hz, max_episode_steps
        # Bounds are provisional: the real controller defines valid PD targets.
        self.action_space = spaces.Box(-np.inf, np.inf, shape=(36,), dtype=np.float32)
        low = np.full(197, -np.inf, dtype=np.float32)
        high = np.full(197, np.inf, dtype=np.float32)
        low[-1], high[-1] = 0.0, 1.0
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self._steps = 0
        self._phase = 0.0

    def _observation(self):
        obs = self.np_random.standard_normal(197).astype(np.float32)
        obs[-1] = self._phase
        return obs

    def _info(self):
        # No physical reward terms or fall detector exist in the stub.
        return dict(phase=float(self._phase), r_pose=0.0, r_vel=0.0,
                    r_ee=0.0, r_com=0.0, r_task=0.0, fall=False)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._steps = 0
        self._phase = 0.0
        return self._observation(), self._info()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("action must be a finite float array of shape (36,)")
        reward = float(np.exp(-np.dot(action, action)))
        self._steps += 1
        # A placeholder cycle, not the actual reference-clip timing.
        self._phase = (self._steps / self.control_hz) % 1.0
        return (self._observation(), reward, False,
                self._steps >= self.max_episode_steps, self._info())
