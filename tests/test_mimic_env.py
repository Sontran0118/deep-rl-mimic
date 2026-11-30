import unittest

import mujoco
import numpy as np

from deepmimic.envs.mimic_env import MimicEnv

ZERO = np.zeros(36, dtype=np.float32)


class MimicEnvContractTests(unittest.TestCase):
    def test_contract_shapes_and_info(self):
        env = MimicEnv()
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.shape, (197,))
        self.assertEqual(env.action_space.shape, (36,))
        self.assertTrue(env.observation_space.contains(obs))
        keys = {"phase", "r_pose", "r_vel", "r_ee", "r_com", "r_task", "fall"}
        self.assertEqual(set(info), keys)
        obs, reward, terminated, truncated, info = env.step(env.sim.controller.qpos_to_action(
            env.ref.pose_at_time(env._time + 1 / 30)[0]))
        self.assertEqual(set(info), keys)
        self.assertTrue(0.0 <= reward <= 1.0)
        self.assertAlmostEqual(obs[-1], info["phase"], places=6)
        with self.assertRaises(ValueError):
            env.step(np.full(36, np.nan))
        with self.assertRaises(NotImplementedError):
            MimicEnv(task_weight=0.5)


class RSITests(unittest.TestCase):
    def test_rsi_samples_start_phase_and_reference_velocity(self):
        env = MimicEnv(use_rsi=True)
        phases = {round(env.reset(seed=s)[1]["phase"], 6) for s in range(8)}
        self.assertGreater(len(phases), 4)
        env.reset(seed=3)
        ref_qpos, ref_qvel = env.ref.pose_at_time(env._time)
        np.testing.assert_allclose(env.data.qpos, ref_qpos, atol=1e-6)
        np.testing.assert_allclose(env.data.qvel, ref_qvel)

    def test_without_rsi_always_starts_at_first_frame(self):
        env = MimicEnv(use_rsi=False)
        first, info = env.reset(seed=0)
        self.assertEqual(info["phase"], 0.0)
        np.testing.assert_allclose(env.data.qpos, env.ref.qpos_frames[0], atol=1e-6)
        for seed in (1, 2, 3):
            obs, _ = env.reset(seed=seed)
            np.testing.assert_array_equal(obs, first)


class ETTests(unittest.TestCase):
    def test_zero_policy_terminates_quickly_on_torso_or_head_contact(self):
        env = MimicEnv(use_rsi=True, use_et=True)
        for seed in range(3):
            env.reset(seed=seed)
            for step in range(1, 61):  # 2 s
                _, reward, terminated, truncated, info = env.step(ZERO)
                if terminated:
                    break
            self.assertTrue(terminated, f"seed {seed} did not terminate within 2 s")
            self.assertFalse(truncated)
            self.assertTrue(info["fall"])
            self.assertEqual(reward, 0.0)
            self.assertTrue(env.fallen())

    def test_fall_uses_contacts_not_root_height(self):
        env = MimicEnv(use_rsi=False)
        env.reset(seed=0)
        model, data = env.model, env.data
        # Root very low (feet sunk into the floor) but torso and head in the air: no fall.
        data.qpos[:] = model.qpos0
        data.qpos[2] = 0.45
        mujoco.mj_forward(model, data)
        self.assertFalse(env.fallen())
        # Lying face up just above the floor: torso and head touch it.
        data.qpos[:] = model.qpos0
        data.qpos[2] = 0.1
        tilt = np.zeros(4)
        mujoco.mju_axisAngle2Quat(tilt, np.array([0.0, 1.0, 0.0]), -np.pi / 2)
        mujoco.mju_mulQuat(data.qpos[3:7], tilt, model.qpos0[3:7].copy())
        mujoco.mj_forward(model, data)
        self.assertTrue(env.fallen())

    def test_without_et_runs_full_horizon_after_falling(self):
        env = MimicEnv(use_rsi=True, use_et=False, max_episode_steps=60)
        env.reset(seed=0)
        fell = False
        for step in range(1, 61):
            _, _, terminated, truncated, info = env.step(ZERO)
            fell |= info["fall"]
            self.assertFalse(terminated)
            if truncated:
                break
        self.assertTrue(fell)
        self.assertTrue(truncated)
        self.assertEqual(step, 60)

    def test_default_horizon_is_20_seconds(self):
        env = MimicEnv()
        self.assertEqual(env.max_episode_steps / env.control_hz, 20.0)


if __name__ == "__main__":
    unittest.main()
