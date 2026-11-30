"""Reference motion playback: phase -> target pose and velocity (paper §5.1, §5.3).

Clip frames are converted to MuJoCo ``qpos`` once, then interpolated:
root position and hinge angles linearly, quaternions (root and ball joints) by
slerp. Reference velocities are finite differences between consecutive frames
(``mj_differentiatePos``, so ``qvel`` follows MuJoCo's convention) and are
interpolated linearly.

For cyclic clips the phase wraps each cycle and the root is shifted
horizontally by the clip's net displacement per cycle, so a looped walk keeps
moving forward instead of snapping back to the start.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from deepmimic.data.loader import load_clip
from deepmimic.envs.humanoid import clip_pose_to_qpos, load_model


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0.0:  # take the shorter arc
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        theta = math.acos(min(dot, 1.0))
        q = (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / math.sin(theta)
    return q / np.linalg.norm(q)


class ReferenceMotion:
    """Kinematic reference for one clip on the MuJoCo humanoid."""

    def __init__(self, clip: str, model: mujoco.MjModel | None = None):
        self.model = model if model is not None else load_model()
        data = load_clip(clip)
        self.name = clip
        self.loop = data["loop"]
        self.frame_dt = data["frame_dt"]
        self.cycle_time = data["cycle_time"]
        self.qpos_frames = np.stack([clip_pose_to_qpos(self.model, f) for f in data["frames"]])
        self.num_frames = len(self.qpos_frames)

        # Quaternion slices in qpos: the free joint's rotation and every ball joint.
        m = self.model
        self._quat_slices = []
        for j in range(m.njnt):
            adr = m.jnt_qposadr[j]
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self._quat_slices.append(slice(adr + 3, adr + 7))
            elif m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                self._quat_slices.append(slice(adr, adr + 4))

        # Per-segment finite-difference velocities; the last frame reuses the last segment.
        vel = np.zeros((self.num_frames, m.nv))
        for i in range(self.num_frames - 1):
            mujoco.mj_differentiatePos(m, vel[i], self.frame_dt,
                                       self.qpos_frames[i], self.qpos_frames[i + 1])
        vel[-1] = vel[-2]
        self.qvel_frames = vel

        # Horizontal root displacement per cycle (MuJoCo world x, y).
        self.cycle_offset = np.zeros(3)
        if self.loop:
            self.cycle_offset[:2] = self.qpos_frames[-1, :2] - self.qpos_frames[0, :2]

    def ref_pose(self, phase: float, cycle: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(qpos, qvel)`` at ``phase`` in [0, 1] of the given cycle."""
        phase = min(max(float(phase), 0.0), 1.0)
        x = phase * (self.num_frames - 1)
        i = min(int(x), self.num_frames - 2)
        t = x - i
        q0, q1 = self.qpos_frames[i], self.qpos_frames[i + 1]
        qpos = (1 - t) * q0 + t * q1
        for sl in self._quat_slices:
            qpos[sl] = _slerp(q0[sl], q1[sl], t)
        qvel = (1 - t) * self.qvel_frames[i] + t * self.qvel_frames[i + 1]
        if self.loop and cycle:
            qpos[:3] += cycle * self.cycle_offset
        return qpos, qvel

    def phase_at(self, time: float) -> tuple[float, int]:
        """Map elapsed time to ``(phase, cycle)``; acyclic clips hold the last frame."""
        if self.loop:
            cycle, rem = divmod(max(time, 0.0), self.cycle_time)
            return rem / self.cycle_time, int(cycle)
        return min(max(time, 0.0) / self.cycle_time, 1.0), 0

    def pose_at_time(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        return self.ref_pose(*self.phase_at(time))
