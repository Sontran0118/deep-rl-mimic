"""MJX port vs the CPU implementation (skipped unless the ``mjx`` extra is installed)."""
import unittest

import mujoco
import numpy as np

try:
    import jax
    import jax.numpy as jnp

    from deepmimic.mjx import math as jm
    from deepmimic.mjx.env import MjxMimic, MjxVecEnv
except ImportError:  # pragma: no cover - depends on optional extra
    jax = None

from deepmimic.envs.mimic_env import MimicEnv
from deepmimic.envs.observation import build_observation
from deepmimic.envs.reward import ImitationReward, TERMS


def _random_quat(rng, n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _random_state(model, rng, base_qpos, scale=0.3):
    qpos = base_qpos + rng.normal(scale=scale, size=model.nq)
    for j in range(model.njnt):
        adr = model.jnt_qposadr[j]
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            qpos[adr + 3:adr + 7] /= np.linalg.norm(qpos[adr + 3:adr + 7])
        elif model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
            qpos[adr:adr + 4] /= np.linalg.norm(qpos[adr:adr + 4])
    return qpos, rng.normal(scale=2.0, size=model.nv)


@unittest.skipIf(jax is None, "requires the mjx extra (jax, mujoco-mjx)")
class MjxMathTests(unittest.TestCase):
    def test_sub_quat_matches_mujoco(self):
        rng = np.random.default_rng(0)
        qa, qb = _random_quat(rng, 50), _random_quat(rng, 50)
        ours = np.asarray(jm.sub_quat(jnp.asarray(qa), jnp.asarray(qb)))
        for i in range(50):
            ref = np.zeros(3)
            mujoco.mju_subQuat(ref, qa[i], qb[i])
            np.testing.assert_allclose(ours[i], ref, atol=2e-5)

    def test_axis_angle_and_zero_axis(self):
        rng = np.random.default_rng(1)
        axes, angles = rng.normal(size=(20, 3)), rng.uniform(-3, 3, size=20)
        ours = np.asarray(jm.axis_angle_to_quat(jnp.asarray(axes), jnp.asarray(angles)))
        for i in range(20):
            ref = np.zeros(4)
            mujoco.mju_axisAngle2Quat(ref, axes[i] / np.linalg.norm(axes[i]), angles[i])
            np.testing.assert_allclose(ours[i], ref, atol=1e-6)
        ident = jm.axis_angle_to_quat(jnp.zeros(3), jnp.array(1.0))
        np.testing.assert_allclose(np.asarray(ident), [1, 0, 0, 0])


@unittest.skipIf(jax is None, "requires the mjx extra (jax, mujoco-mjx)")
class MjxEnvEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = MjxMimic(clip="walk")
        cls.cpu = MimicEnv(clip="walk")
        cls.model = cls.cpu.model

    def test_reference_matches_cpu(self):
        ref_pose = jax.jit(self.env.ref_pose)
        for phase, cycle in ((0.0, 0), (0.37, 0), (0.999, 2), (1.0, 1)):
            q, v = ref_pose(jnp.float32(phase), jnp.float32(cycle))
            cq, cv = self.cpu.ref.ref_pose(phase, cycle)
            np.testing.assert_allclose(np.asarray(q), cq, atol=1e-5)
            np.testing.assert_allclose(np.asarray(v), cv, atol=1e-3)

    def test_pd_torque_and_action_mapping_match_cpu(self):
        rng = np.random.default_rng(2)
        ctrl = self.cpu.sim.controller
        pd = jax.jit(self.env.pd_torque)
        a2q = jax.jit(self.env.action_to_qpos)
        for _ in range(10):
            qpos, qvel = _random_state(self.model, rng, self.cpu.ref.qpos_frames[5])
            action = rng.normal(scale=0.5, size=36)
            target_cpu = ctrl.action_to_qpos(action, qpos)
            target = np.asarray(a2q(jnp.asarray(action, jnp.float32), jnp.asarray(qpos, jnp.float32)))
            np.testing.assert_allclose(target, target_cpu, atol=1e-5)
            data = mujoco.MjData(self.model)
            data.qpos[:], data.qvel[:] = qpos, qvel
            tau_cpu = ctrl.compute_torque(data, target_cpu)
            tau = np.asarray(pd(jnp.asarray(qpos, jnp.float32), jnp.asarray(qvel, jnp.float32),
                                jnp.asarray(target_cpu, jnp.float32)))
            np.testing.assert_allclose(tau, tau_cpu, atol=1e-2, rtol=1e-4)

    def test_observation_and_reward_match_cpu(self):
        rng = np.random.default_rng(3)
        reward_cpu = ImitationReward(self.model)
        kin = jax.jit(self.env.kinematics)
        obs_fn = jax.jit(self.env.observation)
        rew_fn = jax.jit(self.env.reward_terms)
        for i in range(8):
            ref_qpos, ref_qvel = self.cpu.ref.ref_pose(i / 8)
            qpos, qvel = _random_state(self.model, rng, ref_qpos, scale=0.05)
            data = mujoco.MjData(self.model)
            data.qpos[:], data.qvel[:] = qpos, qvel
            obs_cpu = build_observation(self.model, data, 0.3)
            r_cpu, terms_cpu = reward_cpu.compute(data, ref_qpos, ref_qvel)
            k = kin(self.env._data0.replace(qpos=jnp.asarray(qpos, jnp.float32),
                                            qvel=jnp.asarray(qvel, jnp.float32)))
            np.testing.assert_allclose(np.asarray(obs_fn(k, jnp.float32(0.3))), obs_cpu, atol=2e-3, rtol=1e-4)
            r, terms = rew_fn(k, jnp.asarray(ref_qpos, jnp.float32), jnp.asarray(ref_qvel, jnp.float32))
            np.testing.assert_allclose(float(r), r_cpu, atol=1e-4)
            np.testing.assert_allclose(np.asarray(terms), [terms_cpu[t] for t in TERMS], atol=1e-4)

    def test_rollout_tracks_cpu_env(self):
        """Same start state and actions: the trajectories agree over a short horizon.

        Before any new contact (step 0) the two simulators agree to ~1e-7. Once a
        foot strikes the floor, MJX's float32 contact solver and CPU MuJoCo's give
        slightly different impact velocities (the feet's angular velocity differs
        by up to ~1 rad/s), so velocity features get a loose bound while positions
        and orientations stay tight and must not drift apart.
        """
        cpu = MimicEnv(clip="walk", use_rsi=False)
        env = MjxMimic(clip="walk", use_rsi=False)
        cpu.reset(seed=0)
        state, obs = jax.jit(env.reset)(jax.random.PRNGKey(0))
        step = jax.jit(env.step)
        ctrl = cpu.sim.controller
        for k in range(10):
            target, _ = cpu.ref.pose_at_time((k + 1) / 30)
            action = ctrl.qpos_to_action(target)
            obs_cpu, r_cpu, term_cpu, trunc_cpu, info = cpu.step(action)
            state, out = step(state, jnp.asarray(action, jnp.float32))
            obs = np.asarray(out.obs)
            self.assertEqual(bool(out.terminated), term_cpu)
            if k == 0:
                np.testing.assert_allclose(np.asarray(state.data.qpos), cpu.data.qpos, atol=1e-5)
                np.testing.assert_allclose(obs, obs_cpu, atol=1e-3)
            np.testing.assert_allclose(np.asarray(state.data.qpos), cpu.data.qpos, atol=2e-2)
            np.testing.assert_allclose(obs[:106], obs_cpu[:106], atol=2e-2)   # height, positions, rotations
            np.testing.assert_allclose(obs[106:], obs_cpu[106:], atol=1.5)    # velocities (contact-driven)
            self.assertAlmostEqual(float(out.reward), r_cpu, delta=0.03)


@unittest.skipIf(jax is None, "requires the mjx extra (jax, mujoco-mjx)")
class MjxVecEnvTests(unittest.TestCase):
    def test_api_rsi_et_and_autoreset(self):
        venv = MjxVecEnv(8, clip="walk", use_rsi=True, use_et=True)
        obs = venv.reset(seed=0)
        self.assertEqual(obs.shape, (8, 197))
        self.assertGreater(len({round(float(p), 5) for p in obs[:, -1]}), 4)  # RSI phases differ
        zeros = np.zeros((8, 36), dtype=np.float32)
        ended = np.zeros(8, dtype=bool)
        for _ in range(60):  # 2 s of a zero policy: everyone falls and resets
            obs, reward, term, trunc, infos = venv.step(zeros)
            self.assertTrue(np.isfinite(obs).all())
            self.assertTrue(((reward >= 0) & (reward <= 1)).all())
            self.assertTrue((reward[term] == 0).all())
            self.assertTrue(infos["fall"][term].all())
            self.assertFalse(trunc.any())
            ended |= term
        self.assertTrue(ended.all())
        self.assertEqual(set(infos), {"final_observation", "phase", "fall", "r_task", *TERMS})

    def test_truncation_without_et(self):
        venv = MjxVecEnv(4, clip="walk", use_rsi=True, use_et=False, max_episode_steps=5)
        venv.reset(seed=1)
        for k in range(1, 6):
            obs, _, term, trunc, infos = venv.step(np.zeros((4, 36), dtype=np.float32))
            self.assertFalse(term.any())
        self.assertTrue(trunc.all())
        self.assertFalse(np.allclose(infos["final_observation"], obs))


if __name__ == "__main__":
    unittest.main()
