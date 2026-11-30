"""GAE(λ) advantages and TD(λ) value targets (paper §4, §6).

Rollouts are time-major arrays of shape ``(T, N)`` for ``N`` parallel envs.
``next_values[t]`` is ``V(s_{t+1})`` for the transition taken at step ``t``;
when an episode ended at ``t`` that must be the value of the *final*
observation of that episode (vector envs auto-reset, so the rollout's next
observation already belongs to the new episode).

Bootstrapping:
  terminated (fall, ET)      -> no bootstrap: the target is just r_t
  truncated  (time limit)    -> bootstrap with V(final observation)
Either way the GAE recursion stops at the episode boundary.
"""
from __future__ import annotations

import numpy as np


def compute_gae(rewards, values, next_values, terminated, truncated, gamma=0.95, lam=0.95):
    """Return ``(advantages, returns)``; ``returns = advantages + values`` are the TD(λ) targets."""
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    next_values = np.asarray(next_values, dtype=np.float64)
    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)
    if not (rewards.shape == values.shape == next_values.shape == terminated.shape == truncated.shape):
        raise ValueError("all inputs must have the same (T, N) shape")
    if not 0.0 <= gamma <= 1.0 or not 0.0 <= lam <= 1.0:
        raise ValueError("gamma and lam must be in [0, 1]")

    bootstrap = (~terminated).astype(np.float64)
    continues = (~(terminated | truncated)).astype(np.float64)
    deltas = rewards + gamma * bootstrap * next_values - values
    advantages = np.zeros_like(rewards)
    running = np.zeros(rewards.shape[1:])
    for t in reversed(range(rewards.shape[0])):
        running = deltas[t] + gamma * lam * continues[t] * running
        advantages[t] = running
    return advantages, advantages + values


def normalize_advantages(advantages, eps=1e-8):
    """Zero-mean, unit-std over the whole batch."""
    advantages = np.asarray(advantages, dtype=np.float64)
    return (advantages - advantages.mean()) / (advantages.std() + eps)
