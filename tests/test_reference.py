import unittest

import mujoco
import numpy as np

from deepmimic.envs.reference import ReferenceMotion


class ReferenceMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.walk = ReferenceMotion("walk")
        cls.backflip = ReferenceMotion("backflip", model=cls.walk.model)

    def test_frame_phases_return_clip_frames(self):
        ref = self.walk
        for i in (0, 7, ref.num_frames - 1):
            qpos, _ = ref.ref_pose(i / (ref.num_frames - 1))
            np.testing.assert_allclose(qpos, ref.qpos_frames[i], atol=1e-6)

    def test_interpolated_quaternions_are_unit(self):
        for phase in np.linspace(0, 1, 97):
            qpos, _ = self.walk.ref_pose(phase)
            for sl in self.walk._quat_slices:
                self.assertAlmostEqual(np.linalg.norm(qpos[sl]), 1.0, places=6)

    def test_finite_difference_velocity_integrates_to_next_frame(self):
        ref, m = self.walk, self.walk.model
        for i in range(ref.num_frames - 1):
            q = ref.qpos_frames[i].copy()
            mujoco.mj_integratePos(m, q, ref.qvel_frames[i], ref.frame_dt)
            np.testing.assert_allclose(q[:3], ref.qpos_frames[i + 1, :3], atol=1e-6)

    def test_looped_walk_moves_forward_without_teleporting(self):
        ref = self.walk
        end_of_cycle, _ = ref.ref_pose(1.0, cycle=0)
        start_next, _ = ref.ref_pose(0.0, cycle=1)
        np.testing.assert_allclose(end_of_cycle[:2], start_next[:2], atol=1e-6)
        later, _ = ref.pose_at_time(3 * ref.cycle_time + 0.1)
        self.assertGreater(later[0] - ref.qpos_frames[0, 0], 3.0)  # ~1 m/s forward

    def test_phase_wraps_for_cyclic_and_holds_for_acyclic(self):
        phase, cycle = self.walk.phase_at(2.5 * self.walk.cycle_time)
        self.assertAlmostEqual(phase, 0.5)
        self.assertEqual(cycle, 2)
        self.assertEqual(self.backflip.phase_at(10.0), (1.0, 0))
        self.assertFalse(np.any(self.backflip.cycle_offset))


if __name__ == "__main__":
    unittest.main()
