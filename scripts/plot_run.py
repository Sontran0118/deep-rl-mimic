"""Plot training curves from one or more run directories' TensorBoard logs.

    python scripts/plot_run.py runs/walk_rsi1_et1_seed0 --out runs/walk_curves.png

Panels: episode return, episode length, each reward term, and PPO health
(approx KL, clip fraction, explained variance). Several runs overlay in one
figure, labelled by directory name.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

PANELS = [
    ("Episode return", ["episode_return"]),
    ("Episode length (steps)", ["episode_length"]),
    ("Reward terms (mean per step)", ["reward/r_pose", "reward/r_vel", "reward/r_ee", "reward/r_com"]),
    ("Reward per step", ["reward/step_mean"]),
    ("Approx KL / clip fraction", ["ppo/approx_kl", "ppo/clip_fraction"]),
    ("Explained variance", ["ppo/explained_variance"]),
]


def load_scalars(run_dir: Path) -> dict[str, tuple[list, list]]:
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: ([e.step for e in acc.Scalars(tag)], [e.value for e in acc.Scalars(tag)])
            for tag in acc.Tags()["scalars"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for run in args.runs:
        scalars = load_scalars(run)
        multi_run = len(args.runs) > 1
        for ax, (title, tags) in zip(axes.flat, PANELS):
            for tag in tags:
                if tag not in scalars:
                    continue
                steps, values = scalars[tag]
                label = tag.split("/")[-1] if len(tags) > 1 else None
                if multi_run:
                    label = f"{run.name}" + (f" {label}" if label else "")
                ax.plot(steps, values, label=label, linewidth=1.2)
            ax.set_title(title)
            ax.set_xlabel("env steps")
            ax.grid(alpha=0.3)
    for ax in axes.flat:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
