"""Load DeepMimic reference motion clips (``humanoid3d_*.txt``).

Each source file is JSON with a ``Frames`` list. Every frame row is
``[duration, pose(43)]``; the final frame has duration 0 because it only marks
the end of the clip. ``frames`` returned here drop the duration column, so each
row is the 43-value pose laid out as in :data:`POSE_LAYOUT`.

Quaternions are stored ``(w, x, y, z)``. Knees and elbows are 1-DoF angles in
radians. Positions are in metres with y up (the DeepMimic convention); any
conversion to the MuJoCo model's frame belongs to the playback code (#6).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MOTION_DIR = Path(__file__).resolve().parent / "motions"

# (name, size) in file order: root position, then the root and joint rotations.
POSE_LAYOUT = (
    ("root_pos", 3), ("root_rot", 4), ("chest", 4), ("neck", 4),
    ("right_hip", 4), ("right_knee", 1), ("right_ankle", 4),
    ("right_shoulder", 4), ("right_elbow", 1),
    ("left_hip", 4), ("left_knee", 1), ("left_ankle", 4),
    ("left_shoulder", 4), ("left_elbow", 1),
)
POSE_DIM = sum(size for _, size in POSE_LAYOUT)  # 43

# The source files mark every clip "wrap"; the paper treats only locomotion as
# cyclic, so the loop flag is set by clip name instead.
CYCLIC_CLIPS = {"walk": True, "run": True, "spinkick": False, "backflip": False}


def pose_slices() -> dict[str, slice]:
    """Column ranges of each pose component inside a ``frames`` row."""
    slices, start = {}, 0
    for name, size in POSE_LAYOUT:
        slices[name] = slice(start, start + size)
        start += size
    return slices


def clip_path(name: str) -> Path:
    return MOTION_DIR / f"humanoid3d_{name}.txt"


def load_clip(name: str, path: str | Path | None = None) -> dict:
    """Return ``dict(frames, frame_dt, loop, cycle_time)`` for one clip.

    ``frames`` is ``(T, 43)`` float32, ``frame_dt`` the uniform frame duration
    in seconds, ``loop`` whether the motion is cyclic, and ``cycle_time`` the
    clip length in seconds (``(T - 1) * frame_dt``).
    """
    if name not in CYCLIC_CLIPS:
        raise ValueError(f"unknown clip {name!r}; expected one of {sorted(CYCLIC_CLIPS)}")
    path = Path(path) if path is not None else clip_path(name)
    with path.open(encoding="utf-8") as f:
        raw = np.asarray(json.load(f)["Frames"], dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != POSE_DIM + 1 or raw.shape[0] < 2:
        raise ValueError(f"{path}: expected (T>=2, {POSE_DIM + 1}) frames, got {raw.shape}")
    durations = raw[:-1, 0]
    frame_dt = float(durations[0])
    if frame_dt <= 0 or not np.allclose(durations, frame_dt, rtol=1e-4):
        raise ValueError(f"{path}: frame durations are not uniform and positive")
    return dict(
        frames=raw[:, 1:].astype(np.float32),
        frame_dt=frame_dt,
        loop=CYCLIC_CLIPS[name],
        cycle_time=float(durations.sum()),
    )
