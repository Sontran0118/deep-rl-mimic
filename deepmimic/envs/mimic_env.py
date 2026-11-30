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


class MimicEnv(gym.Env):
    """MuJoCo humanoid imitating a reference clip (paper §5), same contract as the stub.

    reset: with ``use_rsi`` the start phase is sampled uniformly in [0, 1)
      (Reference State Initialization); otherwise the episode starts at the
      clip's first frame. Position *and* velocity come from the reference.
    step: one 36-D action is held for 40 physics substeps (30 Hz control),
      then the imitation reward is computed against the reference at the new
      time. ``info`` carries every reward term, the phase and ``fall``.
    termination: ``fall`` is a floor contact by any geom in ``FALL_GEOMS``
      (torso, head). With ``use_et`` a fall ends the episode immediately and
      that step's reward is 0 (Early Termination). Every episode is truncated
      at ``max_episode_steps`` (default 600 = 20 s at 30 Hz, paper §10.4),
      whether or not the character fell.
    """

    metadata = {"render_modes": []}
    FALL_GEOMS = ("torso", "head")

    def __init__(self, *, use_rsi=True, use_et=True, task_weight=0.0,
                 clip="walk", control_hz=30, max_episode_steps=600):
        # Imported here so the stub stays usable without the simulator stack.
        from deepmimic.envs.observation import OBS_DIM, build_observation
        from deepmimic.envs.pd_control import HumanoidSim
        from deepmimic.envs.reference import ReferenceMotion
        from deepmimic.envs.reward import ImitationReward

        if control_hz <= 0 or max_episode_steps <= 0:
            raise ValueError("control_hz and max_episode_steps must be positive")
        if task_weight != 0:
            raise NotImplementedError("task rewards arrive with #20; use task_weight=0")
        self.use_rsi, self.use_et = bool(use_rsi), bool(use_et)
        self.task_weight, self.clip = float(task_weight), clip
        self.control_hz, self.max_episode_steps = control_hz, max_episode_steps
        self._build_observation = build_observation

        self.ref = ReferenceMotion(clip)
        self.sim = HumanoidSim(self.ref.model, control_hz=control_hz)
        self.model, self.data = self.sim.model, self.sim.data
        self.imitation = ImitationReward(self.model)
        self._floor = self.model.geom("floor").id
        self._fall_geoms = {self.model.geom(name).id for name in self.FALL_GEOMS}

        self.action_space = spaces.Box(-np.inf, np.inf, shape=(self.sim.controller.action_dim,),
                                       dtype=np.float32)
        low = np.full(OBS_DIM, -np.inf, dtype=np.float32)
        high = np.full(OBS_DIM, np.inf, dtype=np.float32)
        low[-1], high[-1] = 0.0, 1.0
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self._time = 0.0
        self._steps = 0

    # ----- helpers -------------------------------------------------------------
    def _phase(self):
        return self.ref.phase_at(self._time)[0]

    def _observation(self):
        return self._build_observation(self.model, self.data, self._phase())

    def fallen(self) -> bool:
        """True if a torso/head geom touches the floor in the current contacts."""
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = {c.geom1, c.geom2}
            if self._floor in pair and pair & self._fall_geoms:
                return True
        return False

    def _info(self, terms, fall):
        return dict(phase=float(self._phase()), r_task=0.0, fall=bool(fall), **terms)

    # ----- gym API -------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        start_phase = float(self.np_random.uniform(0.0, 1.0)) if self.use_rsi else 0.0
        self._time = start_phase * self.ref.cycle_time
        self._steps = 0
        self.sim.reset(*self.ref.pose_at_time(self._time))
        self.sim.controller.reset_stats()
        terms = {k: 1.0 for k in ("r_pose", "r_vel", "r_ee", "r_com")}
        return self._observation(), self._info(terms, fall=False)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"action must be a finite float array of shape {self.action_space.shape}")
        self.sim.step(action)
        self._time += 1.0 / self.control_hz
        self._steps += 1
        ref_qpos, ref_qvel = self.ref.pose_at_time(self._time)
        reward, terms = self.imitation.compute(self.data, ref_qpos, ref_qvel)
        fall = self.fallen()
        terminated = self.use_et and fall
        if terminated:
            reward = 0.0
        truncated = not terminated and self._steps >= self.max_episode_steps
        return self._observation(), float(reward), terminated, truncated, self._info(terms, fall)
