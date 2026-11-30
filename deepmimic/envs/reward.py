"""Imitation reward r^I (paper §5.3).

    r^I = 0.65 r^p + 0.1 r^v + 0.15 r^e + 0.1 r^c

    r^p = exp(-2   * sum_j ||q̂_j ⊖ q_j||^2)    rotation angle (rad) per joint
    r^v = exp(-0.1 * sum_j ||q̇̂_j - q̇_j||^2)    joint angular velocity (rad/s)
    r^e = exp(-40  * sum_e ||p̂_e - p_e||^2)    end-effector world position (m)
    r^c = exp(-10  * ||p̂^c - p^c||^2)          center-of-mass world position (m)

Joints j are the root orientation plus the 12 controlled joints. Ball-joint and
root differences use ``mju_subQuat``, which returns the shortest-arc rotation
vector, so q and -q give the same error. Velocities compare the root's angular
velocity and every joint dof (the root's linear velocity is covered by r^c).
End effectors are the feet and hands sites.
"""
from __future__ import annotations

import mujoco
import numpy as np

from deepmimic.envs.humanoid import END_EFFECTOR_SITES

WEIGHTS = dict(r_pose=0.65, r_vel=0.1, r_ee=0.15, r_com=0.1)
SCALES = dict(r_pose=2.0, r_vel=0.1, r_ee=40.0, r_com=10.0)
TERMS = tuple(WEIGHTS)


class ImitationReward:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self._ref_data = mujoco.MjData(model)
        self._sites = [model.site(name).id for name in END_EFFECTOR_SITES]
        # (qpos_adr, dof_adr, kind) for the root rotation and each joint.
        self._rotations = []
        for j in range(model.njnt):
            jtype, qadr, dadr = model.jnt_type[j], model.jnt_qposadr[j], model.jnt_dofadr[j]
            if jtype == mujoco.mjtJoint.mjJNT_FREE:
                self._rotations.append((qadr + 3, dadr + 3, "quat"))
            elif jtype == mujoco.mjtJoint.mjJNT_BALL:
                self._rotations.append((qadr, dadr, "quat"))
            else:
                self._rotations.append((qadr, dadr, "angle"))
        root = next(j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
        self._vel_dofs = np.arange(model.jnt_dofadr[root] + 3, model.nv)  # root angular + joints

    def _positions(self, data: mujoco.MjData):
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        return data.site_xpos[self._sites].copy(), data.subtree_com[1].copy()

    def pose_error(self, qpos, ref_qpos) -> float:
        err, diff = 0.0, np.zeros(3)
        for qadr, _, kind in self._rotations:
            if kind == "quat":
                mujoco.mju_subQuat(diff, ref_qpos[qadr:qadr + 4], qpos[qadr:qadr + 4])
                err += float(diff @ diff)
            else:
                err += float(ref_qpos[qadr] - qpos[qadr]) ** 2
        return err

    def compute(self, data: mujoco.MjData, ref_qpos, ref_qvel) -> tuple[float, dict]:
        """Return ``(r^I, terms)`` for ``data``'s state against the reference state."""
        ref_qpos, ref_qvel = np.asarray(ref_qpos, float), np.asarray(ref_qvel, float)
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                and np.isfinite(ref_qpos).all() and np.isfinite(ref_qvel).all()):
            return 0.0, {k: 0.0 for k in TERMS}

        ee, com = self._positions(data)
        self._ref_data.qpos[:] = ref_qpos
        ref_ee, ref_com = self._positions(self._ref_data)

        vel_diff = ref_qvel[self._vel_dofs] - data.qvel[self._vel_dofs]
        errors = dict(
            r_pose=self.pose_error(data.qpos, ref_qpos),
            r_vel=float(vel_diff @ vel_diff),
            r_ee=float(np.sum((ref_ee - ee) ** 2)),
            r_com=float(np.sum((ref_com - com) ** 2)),
        )
        terms = {k: float(np.exp(-SCALES[k] * errors[k])) for k in TERMS}
        reward = float(sum(WEIGHTS[k] * terms[k] for k in TERMS))
        return reward, terms
