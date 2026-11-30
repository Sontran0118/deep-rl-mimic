# Deep RL Mimic

A course project reproducing selected parts of [DeepMimic](https://arxiv.org/pdf/1804.02717) in MuJoCo and PyTorch: a 34-DoF humanoid imitates motion-capture clips (walk, run, spinkick, backflip) with a PPO policy that drives PD controllers at 30 Hz.

## Setup

Install Python 3.10–3.12 and Git. From the project directory, create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

On macOS or Linux, use `python3.11 -m venv .venv` (any 3.10–3.12; a plain `python3` may be newer than 3.12) and `source .venv/bin/activate`, then the same pip command. Installing the pinned dependencies downloads PyTorch and MuJoCo; this may take time and disk space.

## Common commands

| Command | What it does |
|---|---|
| `make test` | All unit tests (`python -m unittest discover -s tests`). |
| `make smoke` | 1000 steps of the real env + PPO in `runs/smoke/` (seconds). |
| `make gate` | PPO sanity gate on Pendulum-v1; the return should reach about −200. |
| `python scripts/train.py --config configs/walk.yaml` | Full training run for one skill. |
| `python scripts/playback.py --clip walk` | GIF of the reference clip on the humanoid (no physics). |
| `python scripts/pd_sanity.py --clip walk` | PD controller checks: stand, pinned-root tracking, open-loop replay. |
| `python scripts/bench_vec.py` | Environment throughput for 1/8/16/32 parallel envs. |

## Training

`scripts/train.py` reads a per-skill config (`configs/{walk,run,spinkick,backflip}.yaml`) and accepts overrides:

```sh
python scripts/train.py --config configs/walk.yaml --use-rsi false --use-et true --seed 2
python scripts/train.py --config configs/walk.yaml --set ppo.lr_value=0.001 --n-envs 8
python scripts/train.py --config configs/walk.yaml --resume      # continue from latest.pt
```

Each run writes to `runs/{skill}_rsi{0|1}_et{0|1}_seed{seed}/`: the resolved `config.yaml`, TensorBoard scalars (`tensorboard --logdir runs`), and `checkpoints/latest.pt` plus `step_<n>.pt` every `checkpoint_every` steps. A checkpoint holds the policy, value network, observation normalizer, optimizers, RNG states, config and step count. Logged scalars include episode return and length, each reward term (`reward/r_pose`, …), policy and value losses, approximate KL, clip fraction, explained variance and steps/s.

## Environment contract

`MimicEnv` (real MuJoCo simulation) and `StubMimicEnv` (random observations, for debugging) in `deepmimic/envs/mimic_env.py` share the Gymnasium API: `reset(seed=...) -> (obs, info)` and `step(action) -> (obs, reward, terminated, truncated, info)`.

- **Observation:** 197 float32 values in the root's heading frame (root height, per-link position, rotation and velocities), with phase last. See `deepmimic/envs/observation.py`.
- **Action:** 36 PD targets: `(angle, axis)` for each of the 8 ball joints and one angle for each of the 4 hinges, in the joint order tabulated in `deepmimic/assets/humanoid.xml`.
- **Reward:** imitation reward `0.65 r_pose + 0.1 r_vel + 0.15 r_ee + 0.1 r_com` (`deepmimic/envs/reward.py`); `info` carries each term, `r_task`, `phase` and `fall`.
- **Config keys:** `clip`, `use_rsi` (random start phase), `use_et` (terminate when the torso or head touches the floor), `task_weight` (must be 0 until #20), `control_hz`, `max_episode_steps` (600 = 20 s).

## Code map

| Path | Contents |
|---|---|
| `deepmimic/data/` | Reference clips from DeepMimic (MIT) and their loader. |
| `deepmimic/assets/humanoid.xml` | The 13-link, 45 kg humanoid. |
| `deepmimic/envs/` | Reference playback, PD control, observation, reward, `MimicEnv`. |
| `deepmimic/rl/` | Networks, GAE, PPO, vectorized envs, trainer. |
| `configs/` | Per-skill training configs, PD gains, Pendulum gate. |
