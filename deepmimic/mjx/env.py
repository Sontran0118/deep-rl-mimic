"""MimicEnv on MJX: thousands of humanoids stepped in parallel on one accelerator.

This is a functional, batched port of ``deepmimic.envs.mimic_env.MimicEnv``
with the same physics model, PD control, observation, reward, RSI/ET and
episode horizon. Static tables (reference frames, gains, joint and site
indices) are built from the CPU classes, so the two implementations share one
source of truth; ``tests/test_mjx_env.py`` checks them against each other.

``MjxVecEnv`` exposes the vector-env API used by PPO:

    obs = venv.reset(seed)                                  # (N, 197) numpy
    obs, rewards, terminated, truncated, infos = venv.step(actions)

``infos`` is a dict of arrays (batched), with ``final_observation`` holding
the last observation of any episode that ended this step (envs auto-reset).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from deepmimic.envs.humanoid import END_EFFECTOR_SITES
from deepmimic.envs.observation import NUM_BODIES, OBS_DIM
from deepmimic.envs.pd_control import StablePDController, load_gains
from deepmimic.envs.reference import ReferenceMotion
from deepmimic.envs.reward import SCALES, TERMS, WEIGHTS
from deepmimic.mjx.math import (axis_angle_to_quat, quat_conj, quat_mul, quat_to_mat, slerp,
                                sub_quat)

FALL_GEOMS = ("torso", "head")

# On Ampere+ GPUs JAX defaults float32 matmuls to TF32 (~3 significant digits),
# which put observations ~6e-3 off the CPU reference on an RTX 5090 and degrades
# the physics. Use full float32 for every matmul in this process's JAX code.
jax.config.update("jax_default_matmul_precision", "highest")


class EnvState(NamedTuple):
    data: mjx.Data
    time: jax.Array    # time on the reference clock (s); starts at the RSI offset
    steps: jax.Array   # control steps taken this episode
    rng: jax.Array


class StepOut(NamedTuple):
    obs: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    final_obs: jax.Array
    phase: jax.Array
    fall: jax.Array
    terms: jax.Array   # (4,) r_pose, r_vel, r_ee, r_com


class MjxMimic:
    """Single-env pure functions (``reset``, ``step``); batch them with ``jax.vmap``."""

    def __init__(self, *, clip="walk", use_rsi=True, use_et=True, task_weight=0.0,
                 control_hz=30, max_episode_steps=600, gains=None):
        if task_weight != 0:
            raise NotImplementedError("task rewards arrive with #20; use task_weight=0")
        if control_hz <= 0 or max_episode_steps <= 0:
            raise ValueError("control_hz and max_episode_steps must be positive")
        self.use_rsi, self.use_et = bool(use_rsi), bool(use_et)
        self.control_hz, self.max_episode_steps = int(control_hz), int(max_episode_steps)

        ref = ReferenceMotion(clip)
        model = ref.model
        ctrl = StablePDController(model, gains if gains is not None else load_gains())
        self.cpu_model, self.ref_cpu, self.ctrl_cpu = model, ref, ctrl
        self.model = mjx.put_model(model)
        self.substeps = int(round(1.0 / (control_hz * model.opt.timestep)))
        self.dt_sim = float(model.opt.timestep)
        self.action_dim, self.obs_dim = ctrl.action_dim, OBS_DIM
        f32 = lambda x: jnp.asarray(np.asarray(x), dtype=jnp.float32)  # noqa: E731
        i32 = lambda x: jnp.asarray(np.asarray(x), dtype=jnp.int32)  # noqa: E731

        # Reference motion.
        self.loop, self.cycle_time, self.num_frames = ref.loop, float(ref.cycle_time), ref.num_frames
        self.qpos_frames, self.qvel_frames = f32(ref.qpos_frames), f32(ref.qvel_frames)
        self.cycle_offset = f32(ref.cycle_offset)
        self.ref_quat_adr = i32([sl.start for sl in ref._quat_slices])

        # Joint tables (MuJoCo order).
        ball = [j for j in ctrl.joints if j[1] == mujoco.mjtJoint.mjJNT_BALL]
        hinge = [j for j in ctrl.joints if j[1] != mujoco.mjtJoint.mjJNT_BALL]
        self.ball_qadr, self.ball_dadr = i32([j[2] for j in ball]), i32([j[3] for j in ball])
        self.ball_aadr = i32([j[4] for j in ball])
        self.hinge_qadr, self.hinge_dadr = i32([j[2] for j in hinge]), i32([j[3] for j in hinge])
        self.hinge_aadr = i32([j[4] for j in hinge])
        self.ball_limits, self.hinge_limits = f32([j[5] for j in ball]), f32([j[5] for j in hinge])
        self.kp, self.kd = f32(ctrl.kp), f32(ctrl.kd)

        # Observation, reward and termination indices.
        self.site_ids = i32([model.site(n).id for n in END_EFFECTOR_SITES])
        self.floor = int(model.geom("floor").id)
        self.fall_geoms = i32([model.geom(n).id for n in FALL_GEOMS])
        self.weights = f32([WEIGHTS[k] for k in TERMS])
        self.scales = f32([SCALES[k] for k in TERMS])
        self._data0 = mjx.make_data(model)
        if model.nbody - 1 != NUM_BODIES:
            raise ValueError("observation expects 15 bodies")

    # ----- reference ---------------------------------------------------------------
    def ref_pose(self, phase, cycle):
        x = jnp.clip(phase, 0.0, 1.0) * (self.num_frames - 1)
        i = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, self.num_frames - 2)
        t = x - i
        q0, q1 = self.qpos_frames[i], self.qpos_frames[i + 1]
        qpos = (1 - t) * q0 + t * q1
        idx = self.ref_quat_adr[:, None] + jnp.arange(4)
        qpos = qpos.at[idx].set(slerp(q0[idx], q1[idx], t))
        qvel = (1 - t) * self.qvel_frames[i] + t * self.qvel_frames[i + 1]
        if self.loop:
            qpos = qpos.at[:3].add(cycle * self.cycle_offset)
        return qpos, qvel

    def phase_at(self, time):
        time = jnp.maximum(time, 0.0)
        if self.loop:
            cycle = jnp.floor(time / self.cycle_time)
            return (time - cycle * self.cycle_time) / self.cycle_time, cycle
        return jnp.minimum(time / self.cycle_time, 1.0), jnp.zeros_like(time)

    def pose_at_time(self, time):
        return self.ref_pose(*self.phase_at(time))

    # ----- PD control --------------------------------------------------------------
    def action_to_qpos(self, action, base_qpos):
        target = base_qpos
        b = action[self.ball_aadr[:, None] + jnp.arange(4)]  # (n_ball, 4)
        quats = axis_angle_to_quat(b[:, 1:], b[:, 0])
        target = target.at[self.ball_qadr[:, None] + jnp.arange(4)].set(quats)
        return target.at[self.hinge_qadr].set(action[self.hinge_aadr])

    def pos_error(self, qpos, target):
        """``mj_differentiatePos(target (-) qpos)`` restricted to the controlled joints."""
        err = jnp.zeros(self.kp.shape[0], dtype=qpos.dtype)
        qa = self.ball_qadr[:, None] + jnp.arange(4)
        ball_err = sub_quat(target[qa], qpos[qa])
        err = err.at[self.ball_dadr[:, None] + jnp.arange(3)].set(ball_err)
        return err.at[self.hinge_dadr].set(target[self.hinge_qadr] - qpos[self.hinge_qadr])

    def pd_torque(self, qpos, qvel, target):
        stiffness = self.kp * (self.pos_error(qpos, target) - self.dt_sim * qvel)
        damping = -self.kd * qvel
        tau = stiffness + damping
        bd = self.ball_dadr[:, None] + jnp.arange(3)
        ball = tau[bd]
        norms = jnp.linalg.norm(ball, axis=-1)
        scale = jnp.where(norms > self.ball_limits, self.ball_limits / jnp.maximum(norms, 1e-12), 1.0)
        tau = tau.at[bd].set(ball * scale[:, None])
        tau = tau.at[self.hinge_dadr].set(jnp.clip(tau[self.hinge_dadr], -self.hinge_limits,
                                                   self.hinge_limits))
        return (tau - damping).at[:6].set(0.0)

    # ----- observation / reward ----------------------------------------------------------
    def kinematics(self, data):
        data = mjx.kinematics(self.model, data)
        data = mjx.com_pos(self.model, data)
        return mjx.com_vel(self.model, data)

    def observation(self, kin, phase):
        root = 1
        fwd = kin.xmat[root][:, 0]
        heading = jnp.arctan2(fwd[1], fwd[0])
        inv_heading = jnp.array([jnp.cos(-heading / 2), 0.0, 0.0, jnp.sin(-heading / 2)])
        rot = quat_to_mat(inv_heading)
        rel_pos = (kin.xipos[1:] - kin.xpos[root]) @ rot.T
        quats = quat_mul(jnp.broadcast_to(inv_heading, (NUM_BODIES, 4)), kin.xquat[1:])
        quats = jnp.where(quats[:, :1] < 0, -quats, quats)
        # Body COM velocities from the com-based cvel (mj_objectVelocity, world frame).
        ang, lin = kin.cvel[1:, :3], kin.cvel[1:, 3:]
        lin = lin + jnp.cross(ang, kin.xipos[1:] - kin.subtree_com[root])
        vel = jnp.concatenate([lin @ rot.T, ang @ rot.T], axis=1)
        return jnp.concatenate([kin.xpos[root, 2:3], jnp.concatenate([rel_pos, quats], 1).ravel(),
                                vel.ravel(), jnp.atleast_1d(phase)]).astype(jnp.float32)

    def reward_terms(self, kin, ref_qpos, ref_qvel):
        qpos, qvel = kin.qpos, kin.qvel
        root_err = sub_quat(ref_qpos[3:7], qpos[3:7])
        qa = self.ball_qadr[:, None] + jnp.arange(4)
        ball_err = sub_quat(ref_qpos[qa], qpos[qa])
        hinge_err = ref_qpos[self.hinge_qadr] - qpos[self.hinge_qadr]
        pose = jnp.sum(root_err ** 2) + jnp.sum(ball_err ** 2) + jnp.sum(hinge_err ** 2)
        vel = jnp.sum((ref_qvel[3:] - qvel[3:]) ** 2)
        ref_kin = mjx.com_pos(self.model, mjx.kinematics(self.model, self._data0.replace(qpos=ref_qpos)))
        ee = jnp.sum((ref_kin.site_xpos[self.site_ids] - kin.site_xpos[self.site_ids]) ** 2)
        com = jnp.sum((ref_kin.subtree_com[1] - kin.subtree_com[1]) ** 2)
        terms = jnp.exp(-self.scales * jnp.stack([pose, vel, ee, com]))
        finite = jnp.all(jnp.isfinite(qpos)) & jnp.all(jnp.isfinite(qvel))
        terms = jnp.where(finite, terms, 0.0)
        return jnp.sum(self.weights * terms), terms

    def fallen(self, data):
        g = data.contact.geom
        active = data.contact.dist < 0
        hit = ((g[:, 0] == self.floor) & jnp.isin(g[:, 1], self.fall_geoms)) | \
              ((g[:, 1] == self.floor) & jnp.isin(g[:, 0], self.fall_geoms))
        return jnp.any(active & hit)

    # ----- episode -------------------------------------------------------------------
    def reset(self, rng):
        rng, key = jax.random.split(rng)
        start_phase = jax.random.uniform(key) if self.use_rsi else jnp.float32(0.0)
        start = start_phase * self.cycle_time
        qpos, qvel = self.pose_at_time(start)
        data = self._data0.replace(qpos=qpos, qvel=qvel)
        state = EnvState(data=data, time=start, steps=jnp.int32(0), rng=rng)
        obs = self.observation(self.kinematics(data), self.phase_at(start)[0])
        return state, obs

    def step(self, state: EnvState, action):
        target = self.action_to_qpos(action, state.data.qpos)

        def substep(data, _):
            tau = self.pd_torque(data.qpos, data.qvel, target)
            return mjx.step(self.model, data.replace(qfrc_applied=tau)), None

        data, _ = jax.lax.scan(substep, state.data, None, length=self.substeps)
        time = state.time + 1.0 / self.control_hz
        steps = state.steps + 1
        kin = self.kinematics(data)
        phase, _ = self.phase_at(time)
        ref_qpos, ref_qvel = self.pose_at_time(time)
        reward, terms = self.reward_terms(kin, ref_qpos, ref_qvel)
        fall = self.fallen(data)
        terminated = fall & self.use_et
        reward = jnp.where(terminated, 0.0, reward)
        truncated = (~terminated) & (steps >= self.max_episode_steps)
        obs = self.observation(kin, phase)

        done = terminated | truncated
        rng, reset_key = jax.random.split(state.rng)
        reset_state, reset_obs = self.reset(reset_key)
        cont_state = EnvState(data=data, time=time, steps=steps, rng=rng)
        next_state = jax.tree_util.tree_map(lambda r, c: jnp.where(done, r, c), reset_state, cont_state)
        next_obs = jnp.where(done, reset_obs, obs)
        return next_state, StepOut(next_obs, reward, terminated, truncated, obs, phase, fall, terms)


class MjxVecEnv:
    """Batched MJX env with the vector-env API used by ``deepmimic.rl.ppo``."""

    def __init__(self, num_envs: int, **env_kwargs):
        self.env = MjxMimic(**env_kwargs)
        self.num_envs = int(num_envs)
        from gymnasium import spaces
        self.action_space = spaces.Box(-np.inf, np.inf, shape=(self.env.action_dim,), dtype=np.float32)
        low = np.full(OBS_DIM, -np.inf, dtype=np.float32)
        high = np.full(OBS_DIM, np.inf, dtype=np.float32)
        low[-1], high[-1] = 0.0, 1.0
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self._reset = jax.jit(jax.vmap(self.env.reset))
        self._step = jax.jit(jax.vmap(self.env.step))
        self.state = None

    def reset(self, seed: int | None = None):
        keys = jax.random.split(jax.random.PRNGKey(0 if seed is None else seed), self.num_envs)
        self.state, obs = self._reset(keys)
        return np.asarray(obs)

    def step(self, actions):
        actions = jnp.asarray(np.asarray(actions, dtype=np.float32))
        if actions.shape != (self.num_envs, self.env.action_dim) or not bool(jnp.all(jnp.isfinite(actions))):
            raise ValueError(f"actions must be finite with shape ({self.num_envs}, {self.env.action_dim})")
        self.state, out = self._step(self.state, actions)
        out = jax.device_get(out)
        infos = {"final_observation": out.final_obs, "phase": out.phase, "fall": out.fall,
                 "r_task": np.zeros(self.num_envs, dtype=np.float32)}
        for i, k in enumerate(TERMS):
            infos[k] = out.terms[:, i]
        return (out.obs, out.reward.astype(np.float64), out.terminated.astype(bool),
                out.truncated.astype(bool), infos)

    def close(self):
        self.state = None
