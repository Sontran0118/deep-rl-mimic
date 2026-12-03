"""PPO with a clipped surrogate objective (paper §6, #12).

Each iteration collects ``batch_size`` transitions from a vector env, computes
GAE(λ) advantages and TD(λ) value targets, then runs ``epochs`` passes of
shuffled minibatches. The policy and value networks are separate, with their
own Adam optimizers and learning rates. Observations are normalized with a
running normalizer that is updated *after* each update, so the log-probs
recorded during the rollout stay valid for the ratio.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import torch

from deepmimic.rl.gae import compute_gae, normalize_advantages
from deepmimic.rl.networks import ObservationNormalizer, PolicyNet, ValueNet

REWARD_TERMS = ("r_pose", "r_vel", "r_ee", "r_com", "r_task")


@dataclass
class PPOConfig:
    gamma: float = 0.95
    lam: float = 0.95
    clip: float = 0.2
    batch_size: int = 4096
    minibatch_size: int = 256
    epochs: int = 5
    lr_policy: float = 2.5e-5
    lr_value: float = 1e-2
    policy_std: float = 0.05
    max_grad_norm: float | None = None
    target_kl: float | None = None  # stop an update early once KL > 1.5 * target_kl (off by default)

    @classmethod
    def from_dict(cls, d: dict | None) -> "PPOConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise KeyError(f"unknown ppo config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


class EpisodeTracker:
    """Running per-env return/length; finished episodes are collected until drained."""

    def __init__(self, num_envs: int):
        self.returns = np.zeros(num_envs)
        self.lengths = np.zeros(num_envs, dtype=np.int64)
        self.finished_returns, self.finished_lengths = [], []

    def update(self, rewards, dones):
        self.returns += rewards
        self.lengths += 1
        for i in np.flatnonzero(dones):
            self.finished_returns.append(float(self.returns[i]))
            self.finished_lengths.append(int(self.lengths[i]))
            self.returns[i], self.lengths[i] = 0.0, 0

    def drain(self) -> dict:
        out = {}
        if self.finished_returns:
            out = dict(episode_return=float(np.mean(self.finished_returns)),
                       episode_length=float(np.mean(self.finished_lengths)),
                       episodes=len(self.finished_returns))
        self.finished_returns, self.finished_lengths = [], []
        return out


def resolve_device(name: str | None) -> torch.device:
    """``cpu``, ``cuda`` or ``auto`` (cuda when available). MPS is not supported:
    the observation normalizer keeps float64 statistics."""
    name = (name or "cpu").lower()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but torch.cuda.is_available() is False")
    if name not in ("cpu",) and not name.startswith("cuda"):
        raise ValueError(f"unsupported device {name!r}; use cpu, cuda or auto")
    return torch.device(name)


class PPO:
    def __init__(self, obs_dim: int, action_dim: int, config: PPOConfig, seed: int = 0,
                 device: str | torch.device = "cpu"):
        self.config = config
        self.device = device if isinstance(device, torch.device) else resolve_device(device)
        self.policy = PolicyNet(obs_dim, action_dim, std=config.policy_std).to(self.device)
        self.value = ValueNet(obs_dim).to(self.device)
        self.normalizer = ObservationNormalizer(obs_dim).to(self.device)
        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=config.lr_policy)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=config.lr_value)
        self.torch_gen = torch.Generator(device=self.device).manual_seed(seed)
        self.np_rng = np.random.default_rng(seed)

    def _tensor(self, x) -> torch.Tensor:
        # np.require: arrays coming from JAX are read-only, which torch warns about.
        return torch.as_tensor(np.require(x, dtype=np.float32, requirements="W"), device=self.device)

    # ----- acting ---------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        x = self.normalizer(self._tensor(obs))
        dist = self.policy(x)
        if deterministic:
            action = dist.mean
        else:
            noise = torch.randn(dist.mean.shape, generator=self.torch_gen, device=self.device)
            action = dist.mean + noise * dist.base_dist.scale
        return (action.cpu().numpy(), dist.log_prob(action).cpu().numpy(),
                self.value(x).cpu().numpy())

    @torch.no_grad()
    def predict_value(self, obs: np.ndarray) -> np.ndarray:
        return self.value(self.normalizer(self._tensor(obs))).cpu().numpy()

    # ----- rollout ---------------------------------------------------------------
    def collect(self, venv, obs: np.ndarray, num_steps: int, tracker: EpisodeTracker):
        """Run ``num_steps`` vector steps; returns ``(rollout, next_obs, stats)``.

        ``infos`` from the vector env may be a list of per-env dicts or one dict of
        batched arrays (as from the MJX env).
        """
        n = venv.num_envs
        buf = defaultdict(list)
        term_sums, term_count = defaultdict(float), 0
        final_values = []  # (t, env indices, V(final obs)) for truncated episodes
        for t in range(num_steps):
            actions, logp, values = self.act(obs)
            next_obs, rewards, terminated, truncated, infos = venv.step(actions)
            batched = isinstance(infos, dict)
            idx = np.flatnonzero(truncated & ~terminated)
            if idx.size:
                final = (infos["final_observation"][idx] if batched
                         else np.stack([infos[i]["final_observation"] for i in idx]))
                final_values.append((t, idx, self.predict_value(final)))
            if batched:
                for k in REWARD_TERMS:
                    if k in infos:
                        term_sums[k] += float(np.sum(infos[k]))
                term_count += n
            else:
                for info in infos:
                    for k in REWARD_TERMS:
                        if k in info:
                            term_sums[k] += float(info[k])
                    term_count += 1
            tracker.update(rewards, terminated | truncated)
            for key, val in (("obs", obs), ("actions", actions), ("logp", logp), ("values", values),
                             ("rewards", rewards), ("terminated", terminated), ("truncated", truncated)):
                buf[key].append(val)
            obs = next_obs
        rollout = {k: np.stack(v) for k, v in buf.items()}  # (T, N, ...)
        # V(s_{t+1}) is the next step's value estimate, so the value net runs once per step;
        # only the last step and truncated episodes (whose s_{t+1} was replaced by a reset) need more.
        next_values = np.empty_like(rollout["values"])
        next_values[:-1] = rollout["values"][1:]
        next_values[-1] = self.predict_value(obs)
        for t, idx, v in final_values:
            next_values[t, idx] = v
        rollout["next_values"] = next_values
        stats = {f"reward/{k}": v / term_count for k, v in term_sums.items()}
        stats["reward/step_mean"] = float(rollout["rewards"].mean())
        stats.update(tracker.drain())
        stats["samples"] = num_steps * n
        return rollout, obs, stats

    # ----- update ----------------------------------------------------------------
    def update(self, rollout: dict) -> dict:
        cfg = self.config
        adv, returns = compute_gae(rollout["rewards"], rollout["values"], rollout["next_values"],
                                   rollout["terminated"], rollout["truncated"], cfg.gamma, cfg.lam)
        flat = lambda x: x.reshape(-1, *x.shape[2:])  # noqa: E731
        obs = self._tensor(flat(rollout["obs"]))
        actions = self._tensor(flat(rollout["actions"]))
        old_logp = self._tensor(flat(rollout["logp"]))
        adv_t = self._tensor(normalize_advantages(flat(adv)))
        returns_t = self._tensor(flat(returns))
        obs_n = self.normalizer(obs)

        size = obs.shape[0]
        mb = min(cfg.minibatch_size, size)
        logs = defaultdict(list)
        minibatches_per_epoch = -(-size // mb)
        steps_done, stopped_early = 0, False
        for _ in range(cfg.epochs):
            perm = self.np_rng.permutation(size)
            for start in range(0, size, mb):
                idx = torch.as_tensor(perm[start:start + mb], device=self.device)
                logp = self.policy(obs_n[idx]).log_prob(actions[idx])
                log_ratio = logp - old_logp[idx]
                ratio = log_ratio.exp()
                if cfg.target_kl is not None:
                    # Early stop (as in Stable-Baselines3): once this minibatch shows the policy
                    # has moved past 1.5x the KL target, end the whole update before stepping.
                    with torch.no_grad():
                        kl = ((ratio - 1) - log_ratio).mean().item()
                    if kl > 1.5 * cfg.target_kl:
                        stopped_early = True
                        if not logs["ppo/approx_kl"]:  # stopped before any step: still report the KL
                            logs["ppo/approx_kl"].append(torch.tensor(kl))
                        break
                a = adv_t[idx]
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                self.policy_opt.zero_grad()
                policy_loss.backward()
                if cfg.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.policy_opt.step()

                value_loss = 0.5 * (self.value(obs_n[idx]) - returns_t[idx]).square().mean()
                self.value_opt.zero_grad()
                value_loss.backward()
                if cfg.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.value.parameters(), cfg.max_grad_norm)
                self.value_opt.step()

                with torch.no_grad():  # kept on device; one sync at the end of the update
                    logs["loss/policy"].append(policy_loss.detach())
                    logs["loss/value"].append(value_loss.detach())
                    logs["ppo/approx_kl"].append(((ratio - 1) - log_ratio).mean())
                    logs["ppo/clip_fraction"].append(((ratio - 1).abs() > cfg.clip).float().mean())
                steps_done += 1
            if stopped_early:
                break

        with torch.no_grad():
            pred = self.value(obs_n).cpu().numpy()
        var = np.var(flat(returns))
        out = {k: float(torch.stack(v).mean().item()) for k, v in logs.items()}
        out["ppo/epochs_completed"] = steps_done / minibatches_per_epoch
        out["ppo/early_stopped"] = float(stopped_early)
        out["ppo/explained_variance"] = float(1 - np.var(flat(returns) - pred) / var) if var > 0 else 0.0
        out["value/mean_target"] = float(returns.mean())
        # Normalizer statistics change only after the update (see module docstring).
        self.normalizer.update(flat(rollout["obs"]))
        return out

    # ----- checkpointing ------------------------------------------------------------
    def state_dict(self) -> dict:
        return dict(policy=self.policy.state_dict(), value=self.value.state_dict(),
                    normalizer=self.normalizer.state_dict(),
                    policy_opt=self.policy_opt.state_dict(), value_opt=self.value_opt.state_dict(),
                    torch_gen=self.torch_gen.get_state(), np_rng=self.np_rng.bit_generator.state)

    def load_state_dict(self, state: dict):
        self.policy.load_state_dict(state["policy"])
        self.value.load_state_dict(state["value"])
        self.normalizer.load_state_dict(state["normalizer"])
        self.policy_opt.load_state_dict(state["policy_opt"])
        self.value_opt.load_state_dict(state["value_opt"])
        try:
            self.torch_gen.set_state(state["torch_gen"])
        except RuntimeError:  # saved on a different device type: keep the fresh seeded stream
            pass
        self.np_rng.bit_generator.state = state["np_rng"]
