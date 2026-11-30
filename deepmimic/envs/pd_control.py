"""36-D actions -> joint PD targets, PD torques, and the 30 Hz control step.

Action layout (MuJoCo joint order, see ``assets/humanoid.xml``): each ball
joint takes 4 values ``(angle, axis_x, axis_y, axis_z)`` as in DeepMimic, and
each hinge one angle; 8 * 4 + 4 = 36. The axis is normalized, so its scale is
irrelevant; a zero axis means no rotation.

Stable PD, MuJoCo-style. The stiffness term acts on the position predicted one
timestep ahead, ``kp * (target - (q + dt*qdot))`` (Tan et al. 2011), and the
damping ``kd`` is applied *implicitly* by MuJoCo as joint damping under the
``implicitfast`` integrator. Tan's full form instead predicts the acceleration
with ``(M + dt*Kd)``, but that prediction ignores ground contact: for a light
foot standing on the floor it cuts the ankle torque to ~``kp*I/(dt*kd)``
(about 1/7 of ``kp`` here) and the character topples even while standing.

Torque limits apply to the total PD torque: the stiffness torque is clipped so
that stiffness + estimated damping (``-kd * qdot``) stays within the limit.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import yaml

GAINS_PATH = Path(__file__).resolve().parents[2] / "configs" / "pd_gains.yaml"


def load_gains(path: str | Path = GAINS_PATH) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)["joints"]


class StablePDController:
    """Maps actions to targets and computes clipped stiffness torques.

    Construction writes ``kd`` into ``model.dof_damping`` and switches the
    model to the ``implicitfast`` integrator, which is where damping happens.
    """

    def __init__(self, model: mujoco.MjModel, gains: dict | None = None):
        self.model = model
        gains = gains if gains is not None else load_gains()
        nv = model.nv
        self.kp, self.kd = np.zeros(nv), np.zeros(nv)
        self.joints = []  # (name, type, qpos_adr, dof_adr, action_adr, torque_limit)
        action_adr = 0
        for j in range(model.njnt):
            jtype = model.jnt_type[j]
            if jtype == mujoco.mjtJoint.mjJNT_FREE:
                continue
            name = model.joint(j).name
            if name not in gains:
                raise KeyError(f"no PD gains for joint {name!r}")
            g = gains[name]
            dof = model.jnt_dofadr[j]
            ndof = 3 if jtype == mujoco.mjtJoint.mjJNT_BALL else 1
            self.kp[dof:dof + ndof] = g["kp"]
            self.kd[dof:dof + ndof] = g["kd"]
            self.joints.append((name, jtype, model.jnt_qposadr[j], dof, action_adr,
                                float(g["torque_limit"])))
            action_adr += 4 if jtype == mujoco.mjtJoint.mjJNT_BALL else 1
        self.action_dim = action_adr
        unused = set(gains) - {j[0] for j in self.joints}
        if unused:
            raise KeyError(f"gains given for unknown joints: {sorted(unused)}")
        model.dof_damping[:] = self.kd
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        # Index arrays so torque clipping runs without a per-joint Python loop.
        self._names = [j[0] for j in self.joints]
        ball = [i for i, j in enumerate(self.joints) if j[1] == mujoco.mjtJoint.mjJNT_BALL]
        hinge = [i for i, j in enumerate(self.joints) if j[1] != mujoco.mjtJoint.mjJNT_BALL]
        self._ball_idx, self._hinge_idx = np.array(ball), np.array(hinge)
        self._ball_dofs = np.array([[self.joints[i][3] + k for k in range(3)] for i in ball])
        self._hinge_dofs = np.array([self.joints[i][3] for i in hinge])
        self._ball_limits = np.array([self.joints[i][5] for i in ball])
        self._hinge_limits = np.array([self.joints[i][5] for i in hinge])
        self.reset_stats()

    # ----- action <-> target pose -------------------------------------------
    def action_to_qpos(self, action, base_qpos) -> np.ndarray:
        """Target ``qpos``: joints from ``action``, root copied from ``base_qpos``."""
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.action_dim,) or not np.isfinite(action).all():
            raise ValueError(f"action must be finite with shape ({self.action_dim},)")
        target = np.array(base_qpos, dtype=np.float64)
        for _, jtype, qadr, _, aadr, _ in self.joints:
            if jtype == mujoco.mjtJoint.mjJNT_BALL:
                angle, axis = action[aadr], action[aadr + 1:aadr + 4]
                norm = np.linalg.norm(axis)
                quat = np.array([1.0, 0.0, 0.0, 0.0])
                if norm > 1e-8:
                    mujoco.mju_axisAngle2Quat(quat, axis / norm, angle)
                target[qadr:qadr + 4] = quat
            else:
                target[qadr] = action[aadr]
        return target

    def qpos_to_action(self, qpos) -> np.ndarray:
        """Inverse of :meth:`action_to_qpos` (angle in [0, pi], unit axis)."""
        action = np.zeros(self.action_dim)
        for _, jtype, qadr, _, aadr, _ in self.joints:
            if jtype == mujoco.mjtJoint.mjJNT_BALL:
                q = np.array(qpos[qadr:qadr + 4], dtype=np.float64)
                q = q / np.linalg.norm(q)
                if q[0] < 0:
                    q = -q
                s = np.linalg.norm(q[1:])
                action[aadr] = 2.0 * np.arctan2(s, q[0])
                action[aadr + 1:aadr + 4] = q[1:] / s if s > 1e-8 else (1.0, 0.0, 0.0)
            else:
                action[aadr] = qpos[qadr]
        return action

    # ----- torques -----------------------------------------------------------
    def compute_torque(self, data: mujoco.MjData, target_qpos) -> np.ndarray:
        """Clipped stiffness torque in dof space (damping is applied by MuJoCo)."""
        m = self.model
        err = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, err, 1.0, data.qpos, target_qpos)  # target (-) current
        stiffness = self.kp * (err - m.opt.timestep * data.qvel)
        damping = -self.kd * data.qvel
        return self._clip(stiffness + damping) - damping

    def _clip(self, tau: np.ndarray) -> np.ndarray:
        tau = tau.copy()
        ball = tau[self._ball_dofs]  # (n_ball, 3)
        norms = np.sqrt((ball * ball).sum(axis=1))
        ball_sat = norms > self._ball_limits
        if ball_sat.any():
            scale = np.where(ball_sat, self._ball_limits / np.maximum(norms, 1e-12), 1.0)
            tau[self._ball_dofs] = ball * scale[:, None]
        hinge = tau[self._hinge_dofs]
        hinge_sat = np.abs(hinge) > self._hinge_limits
        tau[self._hinge_dofs] = np.clip(hinge, -self._hinge_limits, self._hinge_limits)
        self._sat[self._ball_idx] += ball_sat
        self._sat[self._hinge_idx] += hinge_sat
        self.torque_evaluations += 1
        return tau

    def reset_stats(self):
        self._sat = np.zeros(len(self.joints), dtype=np.int64)
        self.torque_evaluations = 0

    @property
    def saturation_counts(self) -> dict[str, int]:
        return dict(zip(self._names, self._sat.tolist()))

    def saturation_frequency(self) -> dict[str, float]:
        """Fraction of torque evaluations where each joint hit its limit."""
        n = max(self.torque_evaluations, 1)
        return {k: v / n for k, v in self.saturation_counts.items()}


class HumanoidSim:
    """Physics for one character: 30 Hz actions, ``substeps`` PD sim steps each."""

    def __init__(self, model: mujoco.MjModel, gains: dict | None = None, control_hz: int = 30):
        self.model = model
        self.controller = StablePDController(model, gains)
        self.data = mujoco.MjData(model)
        substeps = 1.0 / (control_hz * model.opt.timestep)
        if abs(substeps - round(substeps)) > 1e-6:
            raise ValueError("control period must be a whole number of sim timesteps")
        self.substeps = int(round(substeps))  # 40 at 1200 Hz / 30 Hz

    def reset(self, qpos, qvel=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0.0 if qvel is None else qvel
        mujoco.mj_forward(self.model, self.data)

    def step(self, action):
        """Apply one action (36,) for ``substeps`` physics steps."""
        self.step_to_qpos(self.controller.action_to_qpos(action, self.data.qpos))

    def step_to_qpos(self, target_qpos):
        for _ in range(self.substeps):
            mujoco.mj_step1(self.model, self.data)
            self.data.qfrc_applied[:] = self.controller.compute_torque(self.data, target_qpos)
            mujoco.mj_step2(self.model, self.data)
