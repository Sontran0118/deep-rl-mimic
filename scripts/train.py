"""Train a PPO imitation policy.

    python scripts/train.py --config configs/walk.yaml
    python scripts/train.py --config configs/walk.yaml --use-rsi false --seed 2
    python scripts/train.py --config configs/walk.yaml --resume
    python scripts/train.py --config configs/pendulum.yaml        # PPO sanity gate

Any config value can be overridden with ``--set key.path=value`` (YAML-parsed),
e.g. ``--set ppo.lr_value=0.001``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from deepmimic.rl.trainer import Trainer, apply_overrides, load_config


def _parse_value(text: str):
    """YAML-parse a --set value; also accept floats without a decimal point (1e-4),
    which PyYAML's YAML 1.1 rules would otherwise leave as the string "1e-4"."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    return value


def _bool(text: str) -> bool:
    value = yaml.safe_load(text)
    if not isinstance(value, bool):
        raise argparse.ArgumentTypeError(f"expected true/false, got {text!r}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n-envs", type=int)
    parser.add_argument("--use-rsi", type=_bool, metavar="{true,false}")
    parser.add_argument("--use-et", type=_bool, metavar="{true,false}")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override any config value, e.g. ppo.lr_policy=1e-5")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--run-dir", type=Path, help="override the runs/<name>/ directory")
    parser.add_argument("--resume", action="store_true", help="continue from <run-dir>/checkpoints/latest.pt")
    parser.add_argument("--overwrite", action="store_true", help="delete an existing run directory first")
    args = parser.parse_args()
    if args.total_steps is not None and args.total_steps <= 0:
        parser.error("--total-steps must be positive")

    overrides = {"total_steps": args.total_steps, "seed": args.seed, "n_envs": args.n_envs,
                 "env.use_rsi": args.use_rsi, "env.use_et": args.use_et}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep:
            parser.error(f"--set expects KEY=VALUE, got {item!r}")
        overrides[key] = _parse_value(value)
    config = apply_overrides(load_config(args.config), overrides)
    trainer = Trainer(config, runs_root=args.runs_root, run_dir=args.run_dir,
                      resume=args.resume, overwrite=args.overwrite)
    print(f"Run directory: {trainer.run_dir}")
    steps = trainer.train()
    print(f"Finished at {steps:,} env steps; checkpoint in {trainer.ckpt_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
