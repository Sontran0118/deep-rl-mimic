import unittest

import mujoco
import numpy as np

from deepmimic.envs.humanoid import load_model
from deepmimic.envs.pd_control import HumanoidSim, StablePDController, load_gains
from deepmimic.envs.reference import ReferenceMotion


class PDControlTests(unittest.TestCase):
    def test_gains_yaml_covers_every_joint_and_sets_damping(self):
        model = load_model()
        ctrl = StablePDController(model)
        self.assertEqual(ctrl.action_dim, 36)
        self.assertEqual({j[0] for j in ctrl.joints}, set(load_gains()))
        np.testing.assert_array_equal(model.dof_damping, ctrl.kd)
        self.assertEqual(model.opt.integrator, mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
        with self.assertRaises(KeyError):
            StablePDController(load_model(), {"chest": {"kp": 1, "kd": 1, "torque_limit": 1}})

    def test_action_round_trip(self):
        ref = ReferenceMotion("walk")
        ctrl = StablePDController(ref.model)
        for phase in (0.0, 0.3, 0.8):
            qpos, _ = ref.ref_pose(phase)
            target = ctrl.action_to_qpos(ctrl.qpos_to_action(qpos), qpos)
            diff = np.zeros(ref.model.nv)
            mujoco.mj_differentiatePos(ref.model, diff, 1.0, qpos, target)
            np.testing.assert_allclose(diff, 0.0, atol=1e-6)
        with self.assertRaises(ValueError):
            ctrl.action_to_qpos(np.full(36, np.nan), qpos)

    def test_torques_are_clipped_and_saturation_counted(self):
        model = load_model()
        ctrl = StablePDController(model)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        target = model.qpos0.copy()
        knee = model.jnt_qposadr[model.joint("right_knee").id]
        target[knee] = -3.0  # far from the current 0 rad
        tau = ctrl.compute_torque(data, target)
        knee_dof = model.jnt_dofadr[model.joint("right_knee").id]
        self.assertAlmostEqual(abs(tau[knee_dof]), load_gains()["right_knee"]["torque_limit"])
        self.assertEqual(ctrl.saturation_counts["right_knee"], 1)
        self.assertEqual(ctrl.saturation_frequency()["right_knee"], 1.0)
        np.testing.assert_array_equal(tau[:6], 0.0)

    def test_step_runs_40_substeps_and_holds_standing_pose(self):
        model = load_model()
        sim = HumanoidSim(model)
        self.assertEqual(sim.substeps, 40)
        sim.reset(model.qpos0.copy())
        action = sim.controller.qpos_to_action(model.qpos0)
        sim.step(action)
        self.assertAlmostEqual(sim.data.time, 40 * model.opt.timestep)
        for _ in range(89):  # 3 s total
            sim.step(action)
        self.assertGreater(sim.data.qpos[2], 0.85)
        self.assertTrue(np.isfinite(sim.data.qpos).all())


if __name__ == "__main__":
    unittest.main()
