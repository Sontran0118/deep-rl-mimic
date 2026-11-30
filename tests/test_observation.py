import unittest

import mujoco
import numpy as np

from deepmimic.envs.humanoid import load_model
from deepmimic.envs.observation import OBS_DIM, build_observation
from deepmimic.envs.reference import ReferenceMotion


def _yaw(qpos, qvel, angle, shift):
    """Rotate the whole character about world z by ``angle`` and shift it horizontally."""
    qpos, qvel = qpos.copy(), qvel.copy()
    c, s = np.cos(angle), np.sin(angle)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    qpos[:3] = rz @ qpos[:3] + np.array([shift[0], shift[1], 0.0])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]), qpos[3:7])
    qpos[3:7] = q
    qvel[:3] = rz @ qvel[:3]  # free-joint linear velocity is in world; angular is local
    return qpos, qvel


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = ReferenceMotion("walk")
        cls.model = cls.ref.model

    def _obs(self, qpos, qvel, phase=0.25):
        data = mujoco.MjData(self.model)
        data.qpos[:], data.qvel[:] = qpos, qvel
        return build_observation(self.model, data, phase)

    def test_shape_dtype_and_phase(self):
        qpos, qvel = self.ref.ref_pose(0.4)
        obs = self._obs(qpos, qvel, phase=0.4)
        self.assertEqual(obs.shape, (OBS_DIM,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertAlmostEqual(float(obs[-1]), 0.4, places=6)

    def test_invariant_to_world_yaw_and_horizontal_position(self):
        for phase in (0.1, 0.6):
            qpos, qvel = self.ref.ref_pose(phase)
            base = self._obs(qpos, qvel)
            for angle in (0.7, -2.0, np.pi):
                turned = self._obs(*_yaw(qpos, qvel, angle, shift=(3.0, -5.0)))
                np.testing.assert_allclose(turned, base, atol=1e-5)

    def test_heights_relative_to_root(self):
        qpos, qvel = self.ref.ref_pose(0.3)
        base = self._obs(qpos, qvel)
        lifted = qpos.copy()
        lifted[2] += 1.0
        obs = self._obs(lifted, qvel)
        self.assertAlmostEqual(float(obs[0] - base[0]), 1.0, places=5)
        np.testing.assert_allclose(obs[1:], base[1:], atol=1e-5)

    def test_root_relative_position_is_zero_offset_for_pelvis_joint(self):
        model = load_model()
        obs = self._obs(model.qpos0, np.zeros(model.nv))
        pelvis_com = obs[1:4]  # pelvis COM sits 0.07 m above the joint at the default pose
        np.testing.assert_allclose(pelvis_com, [0.0, 0.0, 0.07], atol=1e-6)
        # Upright and facing +x: the pelvis body frame is DeepMimic's y-up frame,
        # i.e. +90 deg about x relative to the z-up heading frame.
        np.testing.assert_allclose(obs[4:8], [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0], atol=1e-6)

    def test_no_nans_across_random_states(self):
        rng = np.random.default_rng(0)
        data = mujoco.MjData(self.model)
        for _ in range(1000):
            qpos = rng.normal(size=self.model.nq)
            qpos[:3] *= 3.0
            for j in range(self.model.njnt):
                adr = self.model.jnt_qposadr[j]
                jtype = self.model.jnt_type[j]
                if jtype == mujoco.mjtJoint.mjJNT_FREE:
                    qpos[adr + 3:adr + 7] /= np.linalg.norm(qpos[adr + 3:adr + 7])
                elif jtype == mujoco.mjtJoint.mjJNT_BALL:
                    qpos[adr:adr + 4] /= np.linalg.norm(qpos[adr:adr + 4])
            data.qpos[:], data.qvel[:] = qpos, rng.normal(scale=5.0, size=self.model.nv)
            obs = build_observation(self.model, data, rng.random())
            self.assertTrue(np.isfinite(obs).all())


if __name__ == "__main__":
    unittest.main()
