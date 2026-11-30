"""Play a reference clip kinematically on the humanoid (mj_forward, no physics).

Writes a GIF/MP4 by default; ``--viewer`` opens the interactive MuJoCo viewer
instead (on macOS run it with ``mjpython``).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np

from deepmimic.data.loader import CYCLIC_CLIPS
from deepmimic.envs.reference import ReferenceMotion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", default="walk", choices=sorted(CYCLIC_CLIPS))
    parser.add_argument("--cycles", type=int, default=3, help="cycles to play (cyclic clips)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--out", type=Path, help="output .gif or .mp4 (default runs/playback_<clip>.gif)")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--viewer", action="store_true", help="open the interactive viewer")
    args = parser.parse_args()

    ref = ReferenceMotion(args.clip)
    model, data = ref.model, mujoco.MjData(ref.model)
    duration = ref.cycle_time * (args.cycles if ref.loop else 1)
    times = np.arange(0.0, duration, 1.0 / args.fps)

    def set_pose(t):
        data.qpos[:], data.qvel[:] = ref.pose_at_time(t)
        mujoco.mj_forward(model, data)

    if args.viewer:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            start = time.time()
            while viewer.is_running():
                set_pose((time.time() - start) % duration)
                viewer.sync()
                time.sleep(1.0 / args.fps)
        return

    out = args.out or Path("runs") / f"playback_{args.clip}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 3.5, -15.0, 90.0
    frames = []
    with mujoco.Renderer(model, args.height, args.width) as renderer:
        for t in times:
            set_pose(t)
            camera.lookat[:] = [data.qpos[0], data.qpos[1], 0.9]  # follow the root
            renderer.update_scene(data, camera)
            frames.append(renderer.render())
    if out.suffix == ".gif":
        imageio.mimsave(out, frames, duration=1000 / args.fps, loop=0)
    else:
        imageio.mimsave(out, frames, fps=args.fps)
    print(f"Wrote {len(frames)} frames ({duration:.2f}s of {args.clip}) to {out}")


if __name__ == "__main__":
    main()
