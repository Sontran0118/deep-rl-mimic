"""MuJoCo humanoid model and the mapping from clip poses to ``qpos``.

See the header of ``deepmimic/assets/humanoid.xml`` for the joint table. Below
the root, bodies use DeepMimic's local frames, so joint quaternions and hinge
angles copy unchanged; only the root is converted from DeepMimic's y-up world
to MuJoCo's z-up world.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from deepmimic.data.loader import POSE_DIM, pose_slices

MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / "humanoid.xml"
END_EFFECTOR_SITES = ("left_foot", "right_foot", "left_hand", "right_hand")

# +90 deg about x: DeepMimic (x, y, z) with y up -> MuJoCo (x, -z, y) with z up.
_Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
_Y_UP_TO_Z_UP_QUAT = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0])


def load_model(path: str | Path = MODEL_PATH) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(path))


def clip_pose_to_qpos(model: mujoco.MjModel, pose) -> np.ndarray:
    """Convert one 43-value clip pose (``load_clip(...)["frames"][i]``) to ``qpos``."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (POSE_DIM,):
        raise ValueError(f"pose must have shape ({POSE_DIM},), got {pose.shape}")
    slices = pose_slices()
    qpos = np.zeros(model.nq)
    qpos[0:3] = _Y_UP_TO_Z_UP @ pose[slices["root_pos"]]
    root_quat = np.zeros(4)
    mujoco.mju_mulQuat(root_quat, _Y_UP_TO_Z_UP_QUAT, pose[slices["root_rot"]])
    qpos[3:7] = root_quat
    for name, sl in slices.items():
        if name in ("root_pos", "root_rot"):
            continue
        adr = model.jnt_qposadr[model.joint(name).id]
        qpos[adr:adr + (sl.stop - sl.start)] = pose[sl]
    return qpos
