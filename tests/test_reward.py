import unittest

import mujoco
import numpy as np

from deepmimic.envs.reference import ReferenceMotion
from deepmimic.envs.reward import TERMS, WEIGHTS, ImitationReward


class ImitationRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = ReferenceMotion("walk")
        cls.model = cls.ref.model
        cls.reward = ImitationReward(cls.model)

    def _data(self, qpos, qvel):
        data = mujoco.MjData(self.model)
        data.qpos[:], data.qvel[:] = qpos, qvel
        return data

    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)

    def test_self_consistency_reference_state_scores_one(self):
        for phase, cycle in ((0.0, 0), (0.37, 0), (0.9, 2)):
            qpos, qvel = self.ref.ref_pose(phase, cycle)
            r, terms = self.reward.compute(self._data(qpos, qvel), qpos, qvel)
            self.assertEqual(set(terms), set(TERMS))
            for name, value in terms.items():
                self.assertAlmostEqual(value, 1.0, places=6, msg=name)
            self.assertAlmostEqual(r, 1.0, places=6)

    def test_quaternion_double_cover(self):
        qpos, qvel = self.ref.ref_pose(0.5)
        flipped = qpos.copy()
        for j in range(self.model.njnt):
            adr = self.model.jnt_qposadr[j]
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                flipped[adr + 3:adr + 7] *= -1
            elif self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                flipped[adr:adr + 4] *= -1
        self.assertAlmostEqual(self.reward.pose_error(flipped, qpos), 0.0, places=10)
        r, _ = self.reward.compute(self._data(flipped, qvel), qpos, qvel)
        self.assertAlmostEqual(r, 1.0, places=6)

    def test_known_pose_error_in_radians(self):
        qpos, qvel = self.ref.ref_pose(0.2)
        bent = qpos.copy()
        bent[self.model.jnt_qposadr[self.model.joint("right_knee").id]] -= 0.1
        chest = self.model.jnt_qposadr[self.model.joint("chest").id]
        rot = np.zeros(4)
        mujoco.mju_axisAngle2Quat(rot, np.array([0.0, 0.0, 1.0]), 0.2)
        mujoco.mju_mulQuat(bent[chest:chest + 4], qpos[chest:chest + 4].copy(), rot)
        self.assertAlmostEqual(self.reward.pose_error(bent, qpos), 0.1 ** 2 + 0.2 ** 2, places=8)
        _, terms = self.reward.compute(self._data(bent, qvel), qpos, qvel)
        self.assertAlmostEqual(terms["r_pose"], np.exp(-2 * 0.05), places=6)

    def test_com_and_end_effectors_use_world_positions(self):
        qpos, qvel = self.ref.ref_pose(0.6)
        shifted = qpos.copy()
        shifted[0] += 0.1  # move the whole character 10 cm along x
        _, terms = self.reward.compute(self._data(shifted, qvel), qpos, qvel)
        self.assertAlmostEqual(terms["r_com"], np.exp(-10 * 0.01), places=6)
        self.assertAlmostEqual(terms["r_ee"], np.exp(-40 * 4 * 0.01), places=6)
        self.assertAlmostEqual(terms["r_pose"], 1.0, places=6)

    def test_bounded_and_never_nan(self):
        rng = np.random.default_rng(1)
        ref_qpos, ref_qvel = self.ref.ref_pose(0.3)
        for _ in range(300):
            qpos = ref_qpos + rng.normal(scale=0.5, size=self.model.nq)
            for j in range(self.model.njnt):
                adr = self.model.jnt_qposadr[j]
                if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    qpos[adr + 3:adr + 7] /= np.linalg.norm(qpos[adr + 3:adr + 7])
                elif self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                    qpos[adr:adr + 4] /= np.linalg.norm(qpos[adr:adr + 4])
            qvel = rng.normal(scale=10.0, size=self.model.nv)
            r, terms = self.reward.compute(self._data(qpos, qvel), ref_qpos, ref_qvel)
            self.assertTrue(0.0 <= r <= 1.0)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in terms.values()))
        nan_data = self._data(np.full(self.model.nq, np.nan), ref_qvel)
        self.assertEqual(self.reward.compute(nan_data, ref_qpos, ref_qvel)[0], 0.0)


if __name__ == "__main__":
    unittest.main()
