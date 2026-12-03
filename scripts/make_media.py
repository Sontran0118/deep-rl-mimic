"""Render the GIFs and charts used by the project site (docs/) and the slides.

    python scripts/make_media.py skills        # reference vs physics, 4 skills
    python scripts/make_media.py testing       # PD checks: stand, track, open loop
    python scripts/make_media.py cpu_vs_gpu    # same actions on MuJoCo and MJX (needs .[mjx])
    python scripts/make_media.py charts        # experiment curves + throughput
    python scripts/make_media.py all

Physics clips use the PD controller with the root guided along the reference
(the "track" check from scripts/pd_sanity.py). Charts use the numbers logged
by our CPU and GPU runs (EXPERIMENTS below).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from deepmimic.envs.pd_control import HumanoidSim
from deepmimic.envs.reference import ReferenceMotion

OUT = Path(__file__).resolve().parents[1] / "docs" / "media"
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
HZ = 30
W, H = 480, 360
BG = (20, 33, 61)
ACCENT = (217, 101, 31)


def _font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size=size)


def label(frame: np.ndarray, text: str, color=ACCENT) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = _font(20)
    box = draw.textbbox((0, 0), text, font=font)
    draw.rounded_rectangle((10, 10, 10 + box[2] + 20, 10 + box[3] + 14), radius=8, fill=(20, 33, 61))
    draw.text((20, 15), text, font=font, fill=color)
    return np.asarray(img)


def hstack(*frames):
    gap = np.full((frames[0].shape[0], 6, 3), BG, dtype=np.uint8)
    out = [frames[0]]
    for f in frames[1:]:
        out += [gap, f]
    return np.concatenate(out, axis=1)


class Camera:
    def __init__(self, model, distance=3.6, elevation=-12.0, azimuth=90.0):
        self.renderer = mujoco.Renderer(model, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.elevation, self.cam.azimuth = distance, elevation, azimuth

    def render(self, data):
        self.cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.9]
        self.renderer.update_scene(data, self.cam)
        return self.renderer.render()


def save_gif(path: Path, frames, fps=HZ):
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, duration=1000 / fps, loop=0)
    print(f"wrote {path} ({len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB)")


# ----- physics with the root guided along the reference ------------------------------
def tracked_rollout(ref: ReferenceMotion, seconds: float, sim: HumanoidSim | None = None):
    """Yield (reference qpos, simulated qpos) at 30 Hz."""
    sim = sim or HumanoidSim(ref.model)
    m, d, dt = sim.model, sim.data, 1.0 / HZ
    sim.reset(*ref.pose_at_time(0.0))
    for k in range(int(seconds * HZ)):
        target, _ = ref.pose_at_time((k + 1) * dt)
        for s in range(sim.substeps):
            root_q, root_v = ref.pose_at_time(k * dt + (s + 1) * m.opt.timestep)
            d.qpos[:7], d.qvel[:6] = root_q[:7], root_v[:6]
            mujoco.mj_step1(m, d)
            d.qfrc_applied[:] = sim.controller.compute_torque(d, target)
            mujoco.mj_step2(m, d)
        yield target, d.qpos.copy()


def skills():
    clips = {"walk": 3 * 1.2666, "run": 4 * 0.8, "spinkick": 1.6, "backflip": 2.1}
    for clip, seconds in clips.items():
        ref = ReferenceMotion(clip)
        sim = HumanoidSim(ref.model)
        ref_data = mujoco.MjData(ref.model)
        cam_ref, cam_sim = Camera(ref.model), Camera(ref.model)
        frames = []
        for ref_q, sim_q in tracked_rollout(ref, seconds, sim):
            ref_data.qpos[:] = ref_q
            mujoco.mj_forward(ref.model, ref_data)
            left = label(cam_ref.render(ref_data), f"Reference: {clip}", (230, 230, 230))
            mujoco.mj_forward(sim.model, sim.data)
            right = label(cam_sim.render(sim.data), "MuJoCo physics")
            frames.append(hstack(left, right))
        save_gif(OUT / f"skill_{clip}.gif", frames)


# ----- testing before training --------------------------------------------------------
def testing():
    ref = ReferenceMotion("walk")
    seconds = 3.0
    # 1) stand: hold the default pose
    stand = HumanoidSim(ref.model)
    stand.reset(ref.model.qpos0.copy())
    cam1 = Camera(ref.model)
    stand_frames = []
    for _ in range(int(seconds * HZ)):
        stand.step_to_qpos(ref.model.qpos0)
        stand_frames.append(label(cam1.render(stand.data), "1. Stand: holds 10 s"))
    # 2) track with the root guided
    track = HumanoidSim(ref.model)
    cam2 = Camera(ref.model)
    track_frames = []
    for _ in tracked_rollout(ref, seconds, track):
        mujoco.mj_forward(track.model, track.data)
        track_frames.append(label(cam2.render(track.data), "2. Track: joints within 3.4°"))
    # 3) open loop, free root: falls without a policy
    free = HumanoidSim(ref.model)
    free.reset(*ref.pose_at_time(0.0))
    cam3 = Camera(ref.model)
    free_frames = []
    for k in range(int(seconds * HZ)):
        target, _ = ref.pose_at_time((k + 1) / HZ)
        free.step(free.controller.qpos_to_action(target))
        free_frames.append(label(cam3.render(free.data), "3. No policy: falls at ~1 s", (240, 120, 100)))
    save_gif(OUT / "testing_pd.gif", [hstack(a, b, c) for a, b, c in zip(stand_frames, track_frames, free_frames)])


# ----- CPU MuJoCo vs GPU MJX --------------------------------------------------------------
def cpu_vs_gpu():
    import jax
    import jax.numpy as jnp

    from deepmimic.envs.mimic_env import MimicEnv
    from deepmimic.mjx.env import MjxMimic

    cpu = MimicEnv(clip="walk", use_rsi=False, use_et=False)
    gpu = MjxMimic(clip="walk", use_rsi=False, use_et=False)
    cpu.reset(seed=0)
    state, _ = jax.jit(gpu.reset)(jax.random.PRNGKey(0))
    step = jax.jit(gpu.step)
    gpu_data = mujoco.MjData(cpu.model)
    cam_cpu, cam_gpu = Camera(cpu.model), Camera(cpu.model)
    frames = []
    for k in range(int(1.6 * HZ)):
        target, _ = cpu.ref.pose_at_time((k + 1) / HZ)
        action = cpu.sim.controller.qpos_to_action(target)
        cpu.step(action)
        state, _ = step(state, jnp.asarray(action, jnp.float32))
        gpu_data.qpos[:] = np.asarray(state.data.qpos)
        mujoco.mj_forward(cpu.model, gpu_data)
        frames.append(hstack(label(cam_cpu.render(cpu.data), "CPU: MuJoCo (float64)", (230, 230, 230)),
                             label(cam_gpu.render(gpu_data), "GPU: MJX in JAX (float32)")))
    save_gif(OUT / "cpu_vs_gpu.gif", frames)


# ----- charts --------------------------------------------------------------------------
# (env steps, episode return, episode length) logged by each run.
EXPERIMENTS = {
    "GPU, batch 65k, lr 2.5e-5 (paper lr)": dict(sps=9800, color="#8A94A6", rows=[
        (131072, 3.36, 29.1), (196608, 4.03, 36.3), (262144, 3.46, 30.3), (327680, 3.84, 35.7),
        (393216, 3.50, 30.7), (458752, 3.75, 34.5), (524288, 3.53, 31.1), (589824, 3.66, 33.5),
        (655360, 3.55, 31.8)]),
    "GPU, batch 65k, lr 2.5e-4 (diverged)": dict(sps=9800, color="#C0392B", rows=[
        (131072, 3.36, 29.1), (393216, 3.50, 30.7), (655360, 3.55, 31.6), (983040, 3.61, 32.5),
        (1310720, 3.64, 32.5), (1638400, 3.67, 32.3), (1966080, 3.70, 32.5), (2293760, 3.74, 32.0),
        (2621440, 3.78, 32.4), (3866624, 3.94, 32.3)]),
    "GPU, batch 65k, lr 1e-4 + KL guard": dict(sps=9200, color="#4A90C2", rows=[
        (589824, 3.68, 33.4), (1114112, 3.64, 32.2), (1638400, 3.76, 32.1), (2162688, 3.88, 32.1),
        (2686976, 4.01, 31.9), (3211264, 4.20, 32.2), (3735552, 4.46, 32.5), (4259840, 4.79, 32.7),
        (4784128, 5.21, 33.4), (5001216, 5.46, 33.8)]),
    "GPU, batch 16k, lr 1e-4 + KL guard (chosen)": dict(sps=7940, color="#D9651F", rows=[
        (425984, 3.82, 35.4), (835584, 3.70, 32.9), (1245184, 3.98, 31.7), (1654784, 4.83, 32.1),
        (2064384, 6.79, 33.6), (2473984, 8.64, 36.2), (2883584, 10.92, 42.0), (3293184, 13.03, 45.7),
        (3702784, 14.82, 48.7), (4001792, 17.34, 54.9)]),
}
KL_DIVERGED = [(983040, 0.015), (1310720, 0.0168), (1638400, 0.8645), (1966080, 71.88),
               (2293760, 213.5), (2621440, 318.7), (2752512, 5804.6), (3866624, 100.3)]


def _cpu_run():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(OUT.parents[1] / "runs" / "walk_1m_check"), size_guidance={"scalars": 0})
    acc.Reload()
    ret = {e.step: e.value for e in acc.Scalars("episode_return")}
    ln = {e.step: e.value for e in acc.Scalars("episode_length")}
    steps = sorted(set(ret) & set(ln))[::4]
    return dict(sps=1960, color="#2E8B57", rows=[(s, ret[s], ln[s]) for s in steps])


def _fig_frames(draw, n=48, hold=24):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames = []
    for i in range(1, n + 1):
        fig = draw(plt, i / n)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    return frames + [frames[-1]] * hold


def charts():
    runs = {"CPU, 16 envs, batch 4096 (paper settings)": _cpu_run(), **EXPERIMENTS}

    def experiments(plt, t):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=90)
        for name, r in runs.items():
            rows = np.array(r["rows"])
            minutes = rows[:, 0] / r["sps"] / 60
            keep = minutes <= t * 9.0
            kw = dict(color=r["color"], lw=3 if "chosen" in name else 2, label=name)
            axes[0].plot(minutes[keep], rows[keep, 1], **kw)
            axes[1].plot(minutes[keep], rows[keep, 2], **kw)
        for ax, title in zip(axes, ["Episode return", "Episode length (steps at 30 Hz)"]):
            ax.set_xlim(0, 9.0)
            ax.set_xlabel("wall-clock minutes")
            ax.set_title(title, fontsize=13, loc="left")
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylim(2.5, 19)
        axes[1].set_ylim(26, 66)
        axes[0].legend(fontsize=8.5, loc="upper left", frameon=False)
        fig.tight_layout()
        return fig

    save_gif(OUT / "experiments.gif", _fig_frames(experiments), fps=15)

    def kl(plt, t):
        fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=90)
        rows = np.array(KL_DIVERGED)
        keep = rows[:, 0] <= t * rows[-1, 0]
        ax.semilogy(rows[keep, 0] / 1e6, rows[keep, 1], color="#C0392B", lw=2.5, marker="o")
        ax.axhline(0.05, color="#D9651F", ls="--", lw=1.5)
        ax.text(0.05, 0.07, "target_kl = 0.05 (guard added afterwards)", color="#D9651F", fontsize=10)
        ax.set_xlim(0.8, 4.0)
        ax.set_ylim(0.005, 2e4)
        ax.set_xlabel("env steps (millions)")
        ax.set_title("lr 2.5e-4: approximate KL per update", loc="left")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig

    save_gif(OUT / "kl_divergence.gif", _fig_frames(kl, n=32), fps=15)

    def throughput(plt, t):
        fig, ax = plt.subplots(figsize=(10, 4.4), dpi=90)
        labels = ["CPU\n1 env", "CPU\n8", "CPU\n16", "CPU\n32", "GPU\n512", "GPU\n1,024", "GPU\n2,048", "GPU\n4,096"]
        values = [740, 3004, 3695, 4000, 3105, 5148, 8164, 11181]
        colors = ["#2E8B57"] * 4 + ["#D9651F"] * 4
        ax.bar(labels, [v * min(1.0, t * 1.4) for v in values], color=colors)
        if t >= 0.75:
            for i, v in enumerate(values):
                ax.text(i, v + 200, f"{v:,}", ha="center", fontsize=10)
        ax.set_ylim(0, 12500)
        ax.set_ylabel("env steps / second")
        ax.set_title("Simulation throughput: MacBook CPU (MuJoCo) vs RTX 5090 (MJX)", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig

    save_gif(OUT / "throughput.gif", _fig_frames(throughput, n=30), fps=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["skills", "testing", "cpu_vs_gpu", "charts", "all"])
    args = parser.parse_args()
    jobs = {"skills": skills, "testing": testing, "cpu_vs_gpu": cpu_vs_gpu, "charts": charts}
    for name, job in jobs.items():
        if args.what in (name, "all"):
            job()


if __name__ == "__main__":
    main()
