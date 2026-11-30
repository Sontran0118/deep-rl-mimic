"""PD gain sanity checks (#8).

1. stand:  hold the default pose for ``--seconds``; the character must not fall.
2. track:  follow the clip with the root pinned to the reference (puppet), so
           only the joint controllers are tested; reports joint tracking error.
3. replay: follow the clip with a free root, reference poses as actions, open
           loop. Without balance feedback this falls within about a gait cycle;
           the trained policy is what supplies that feedback.

All modes report per-joint torque saturation frequency.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from deepmimic.data.loader import CYCLIC_CLIPS
from deepmimic.envs.humanoid import load_model
from deepmimic.envs.pd_control import HumanoidSim, load_gains
from deepmimic.envs.reference import ReferenceMotion

CONTROL_HZ = 30


def _fall_time(heights, threshold, dt):
    below = np.flatnonzero(np.asarray(heights) < threshold)
    return None if below.size == 0 else (below[0] + 1) * dt


def stand(seconds=10.0, gains=None, fall_height=0.6):
    model = load_model()
    sim = HumanoidSim(model, gains=gains)
    sim.reset(model.qpos0.copy())
    heights = []
    for _ in range(int(seconds * CONTROL_HZ)):
        sim.step_to_qpos(model.qpos0)
        heights.append(sim.data.qpos[2])
    return dict(fell_at=_fall_time(heights, fall_height, 1 / CONTROL_HZ),
                saturation=sim.controller.saturation_frequency())


def track(clip="walk", seconds=5.0, gains=None):
    ref = ReferenceMotion(clip)
    sim = HumanoidSim(ref.model, gains=gains)
    m, d, dt = sim.model, sim.data, 1.0 / CONTROL_HZ
    sim.reset(*ref.pose_at_time(0.0))
    errors = []
    for k in range(int(seconds * CONTROL_HZ)):
        target, _ = ref.pose_at_time((k + 1) * dt)
        for s in range(sim.substeps):
            root_q, root_v = ref.pose_at_time(k * dt + (s + 1) * m.opt.timestep)
            d.qpos[:7], d.qvel[:6] = root_q[:7], root_v[:6]
            mujoco.mj_step1(m, d)
            d.qfrc_applied[:] = sim.controller.compute_torque(d, target)
            mujoco.mj_step2(m, d)
        err = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, err, 1.0, d.qpos, target)
        errors.append(np.abs(err[6:]))
    return dict(joint_err_deg=np.degrees(np.array(errors)),
                saturation=sim.controller.saturation_frequency())


def replay(clip="walk", seconds=5.0, gains=None, fall_height=0.5, render=None):
    ref = ReferenceMotion(clip)
    sim = HumanoidSim(ref.model, gains=gains)
    sim.reset(*ref.pose_at_time(0.0))
    dt, heights, frames = 1.0 / CONTROL_HZ, [], []
    renderer = mujoco.Renderer(ref.model, 360, 480) if render else None
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 3.5, -15.0, 90.0
    for k in range(int(seconds * CONTROL_HZ)):
        target, _ = ref.pose_at_time((k + 1) * dt)
        sim.step(sim.controller.qpos_to_action(target))
        heights.append(sim.data.qpos[2])
        if renderer is not None:
            camera.lookat[:] = [sim.data.qpos[0], sim.data.qpos[1], 0.9]
            renderer.update_scene(sim.data, camera)
            frames.append(renderer.render())
    if renderer is not None:
        Path(render).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(render, frames, duration=1000 / CONTROL_HZ, loop=0)
        renderer.close()
    return dict(fell_at=_fall_time(heights, fall_height, dt),
                saturation=sim.controller.saturation_frequency())


def _print_saturation(saturation):
    busy = {k: v for k, v in saturation.items() if v > 0}
    print("  torque saturation:", ", ".join(f"{k} {v:.1%}" for k, v in busy.items()) or "none")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", default="walk", choices=sorted(CYCLIC_CLIPS))
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--gains", type=Path, help="override configs/pd_gains.yaml")
    parser.add_argument("--render", type=Path, help="write a GIF of the open-loop replay")
    args = parser.parse_args()
    gains = load_gains(args.gains) if args.gains else None

    r = stand(max(args.seconds, 10.0), gains)
    print(f"stand:  {'FELL at %.2fs' % r['fell_at'] if r['fell_at'] else 'held the default pose for 10s'}")
    _print_saturation(r["saturation"])

    r = track(args.clip, args.seconds, gains)
    e = r["joint_err_deg"]
    print(f"track:  {args.clip} with pinned root, joint error mean {e.mean():.1f} deg, "
          f"p95 {np.percentile(e, 95):.1f} deg, max {e.max():.1f} deg")
    _print_saturation(r["saturation"])

    r = replay(args.clip, args.seconds, gains, render=args.render)
    print(f"replay: {args.clip} open loop, "
          f"{'fell at %.2fs' % r['fell_at'] if r['fell_at'] else 'stayed upright'} "
          f"(expected without a policy)")
    _print_saturation(r["saturation"])


if __name__ == "__main__":
    main()
