"""197-D character state (paper §5.1), laid out as in DeepMimic's controller.

All link features are expressed in the root's *heading frame*: origin at the
root (pelvis joint), z up, x along the root's facing direction projected onto
the ground. The observation is invariant to the character's world yaw and
horizontal position.

  index      size  feature
  0          1     root height above the ground (world z of the pelvis joint)
  1-105      15x7  per body: COM position relative to the root (3), then
                   orientation quaternion (w, x, y, z) with w >= 0 (4)
  106-195    15x6  per body: COM linear velocity (3), angular velocity (3)
  196        1     phase in [0, 1]

Bodies are the model's 15 links in MuJoCo order (pelvis, torso, head, arms,
hands, legs, feet). The root height is the only absolute height; every other
position is relative to the root.
"""
from __future__ import annotations

import mujoco
import numpy as np

OBS_DIM = 197
NUM_BODIES = 15


def _heading_quat_inv(root_xmat: np.ndarray) -> np.ndarray:
    forward = root_xmat.reshape(3, 3)[:, 0]  # root's local x axis in world
    heading = np.arctan2(forward[1], forward[0])
    return np.array([np.cos(-heading / 2), 0.0, 0.0, np.sin(-heading / 2)])


def build_observation(model: mujoco.MjModel, data: mujoco.MjData, phase: float) -> np.ndarray:
    """Return the (197,) float32 observation for ``data``'s current qpos/qvel."""
    if model.nbody - 1 != NUM_BODIES:
        raise ValueError(f"expected {NUM_BODIES} bodies, model has {model.nbody - 1}")
    # Refresh positions and velocities: after mj_step they describe the previous state.
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)

    root = 1
    inv_heading = _heading_quat_inv(data.xmat[root])
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, inv_heading)
    rot = rot.reshape(3, 3)

    bodies = slice(1, model.nbody)
    rel_pos = (data.xipos[bodies] - data.xpos[root]) @ rot.T

    quats = np.empty((NUM_BODIES, 4))
    for i, b in enumerate(range(1, model.nbody)):
        mujoco.mju_mulQuat(quats[i], inv_heading, data.xquat[b])
    quats[quats[:, 0] < 0] *= -1.0

    vel = np.empty((NUM_BODIES, 6))
    buf = np.zeros(6)
    for i, b in enumerate(range(1, model.nbody)):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, buf, 0)
        vel[i, :3] = rot @ buf[3:]  # linear
        vel[i, 3:] = rot @ buf[:3]  # angular

    obs = np.concatenate([
        [data.xpos[root, 2]],
        np.concatenate([rel_pos, quats], axis=1).ravel(),
        vel.ravel(),
        [phase],
    ])
    return obs.astype(np.float32)
