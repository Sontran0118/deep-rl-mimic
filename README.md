# Deep RL Mimic

A course project reproducing selected parts of [DeepMimic](https://arxiv.org/pdf/1804.02717) in MuJoCo and PyTorch. The current implementation is an M0 scaffold: the environment and training command are **synthetic smoke tests**, not the paper's simulator, imitation reward, or PPO algorithm. Motion clips, the humanoid, and full training are future work.

## Setup

Install Python 3.10–3.12 and Git. From the project directory, create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`, then the same pip command. Windows users can run `.\.venv\Scripts\python.exe -m pip install -e .` without activating the environment. Installing the pinned dependencies downloads PyTorch and MuJoCo; this may take time and disk space.

Run the integration smoke test from the repository root:

```sh
python scripts/train.py --config configs/walk.yaml --total-steps 1000
```

Or run `make smoke` where Make is available. This tests environment reset/step, policy sampling, value prediction, and basic gradient updates. It does **not** establish that PPO or motion imitation works. Use `python -m unittest discover -s tests` for the interface and network checks.

## Proposed environment contract

`StubMimicEnv` in `deepmimic/envs/mimic_env.py` exposes Gymnasium `reset(seed=...) -> (observation, info)` and `step(action) -> (observation, reward, terminated, truncated, info)`. Observations are float32 with 197 values, the last being phase in [0, 1]; actions are 36 float32 PD target components. `info` contains `phase`, `r_pose`, `r_vel`, `r_ee`, `r_com`, `r_task`, and `fall`. The stub returns random observations, no physical reward components, and synthetic reward `exp(-||action||²)`; episode time limits set `truncated`. The config keys `clip`, `use_rsi`, `use_et`, `task_weight`, and `control_hz` are accepted but RSI, ET, real clip timing, and task rewards are not implemented.

Action bounds, joint ordering, and exact observation feature layout remain provisional until Son and Harvey agree on the real humanoid. No action clipping is applied to the Gaussian policy in the stub. **Both teammates must sign off on the contract** before issue #4 can be closed. Both teammates also need to verify these setup instructions on their own machines for issue #1.

## Networks

`deepmimic.rl.networks` provides separate `PolicyNet` and `ValueNet` models with the paper's 1024/512 ReLU layers. `PolicyNet(obs)` returns a diagonal Gaussian distribution; its configurable standard deviation defaults to 0.05 radians and is a non-trainable buffer. `ObservationNormalizer` is updated explicitly during training and has checkpointable statistics via `state_dict()`. Save its state with the policy and value state when checkpointing is added.
