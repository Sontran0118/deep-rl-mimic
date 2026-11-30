import unittest

import mujoco
import numpy as np

from deepmimic.data.loader import load_clip
from deepmimic.envs.humanoid import END_EFFECTOR_SITES, clip_pose_to_qpos, load_model


class HumanoidModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_table_1_spec(self):
        m = self.model
        self.assertEqual(m.nq, 43)
        self.assertEqual(m.nv, 34)
        self.assertAlmostEqual(m.body_subtreemass[m.body("pelvis").id], 45.0, places=3)
        self.assertAlmostEqual(m.opt.timestep, 1 / 1200, places=8)
        types = [m.jnt_type[j] for j in range(1, m.njnt)]
        self.assertEqual(types.count(mujoco.mjtJoint.mjJNT_BALL), 8)
        self.assertEqual(types.count(mujoco.mjtJoint.mjJNT_HINGE), 4)
        hinges = {m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
        self.assertEqual(hinges, {"left_knee", "right_knee", "left_elbow", "right_elbow"})
        for site in END_EFFECTOR_SITES:
            m.site(site)  # raises KeyError if missing

    def test_default_pose_height_and_feet_on_floor(self):
        d = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, d)
        head = self.model.geom("head")
        self.assertAlmostEqual(d.geom_xpos[head.id][2] + head.size[0], 1.62, delta=0.01)
        for foot in ("left_foot", "right_foot"):
            g = self.model.geom(foot)
            self.assertAlmostEqual(d.geom_xpos[g.id][2] - g.size[1], 0.0, delta=0.002)
        self.assertEqual(sum(w.number for w in d.warning), 0)

    def test_passive_settle_is_stable(self):
        # No actuators yet (#8), so the character slumps; it must not explode.
        d = mujoco.MjData(self.model)
        mujoco.mj_step(self.model, d, nstep=1200)
        self.assertTrue(np.isfinite(d.qpos).all())
        self.assertEqual(sum(w.number for w in d.warning), 0)
        self.assertGreater(d.qpos[2], 0.0)

    def test_walk_clip_poses_keep_feet_near_floor(self):
        d = mujoco.MjData(self.model)
        lowest = []
        for pose in load_clip("walk")["frames"]:
            d.qpos[:] = clip_pose_to_qpos(self.model, pose)
            mujoco.mj_kinematics(self.model, d)
            lowest.append(min(d.geom_xpos[self.model.geom(f).id][2] - 0.0275
                              for f in ("left_foot", "right_foot")))
        self.assertAlmostEqual(float(np.median(lowest)), 0.0, delta=0.02)
        self.assertGreater(min(lowest), -0.03)


if __name__ == "__main__":
    unittest.main()
