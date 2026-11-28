"""Short integration smoke run; the real PPO trainer is a later milestone."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from deepmimic.envs.mimic_env import StubMimicEnv
from deepmimic.rl.networks import ObservationNormalizer, PolicyNet, ValueNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=1000)
    args = parser.parse_args()
    if args.total_steps <= 0:
        parser.error("--total-steps must be positive")
    with args.config.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = int(config.get("seed", 0))
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = StubMimicEnv(**config["env"])
    policy = PolicyNet(std=float(config.get("policy_std", 0.05)))
    value = ValueNet()
    normalizer = ObservationNormalizer()
    optimizer = torch.optim.Adam(list(policy.parameters()) + list(value.parameters()), lr=1e-4)
    obs, _ = env.reset(seed=seed)
    obs_batch, action_batch, reward_batch = [], [], []
    episode_return, completed = 0.0, 0
    print("Stub smoke run: synthetic reward, simple policy-gradient update; not PPO or real training.")
    for step in range(args.total_steps):
        with torch.no_grad():
            normalized = normalizer(torch.from_numpy(obs))
            action = policy(normalized).sample().numpy()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        obs_batch.append(obs)
        action_batch.append(action)
        reward_batch.append(reward)
        episode_return += reward
        obs = next_obs
        if terminated or truncated:
            completed += 1
            print(f"episode={completed} step={step + 1} synthetic_return={episode_return:.3f}")
            obs, _ = env.reset()
            episode_return = 0.0
        if len(obs_batch) >= 128 or step + 1 == args.total_steps:
            states = torch.from_numpy(np.stack(obs_batch))
            actions = torch.from_numpy(np.stack(action_batch))
            rewards = torch.tensor(reward_batch, dtype=torch.float32)
            states_norm = normalizer(states)
            predicted = value(states_norm)
            # Synthetic one-step reward is sufficient to exercise gradients here.
            loss = -(policy(states_norm).log_prob(actions) * (rewards - predicted.detach())).mean()
            loss = loss + 0.5 * (predicted - rewards).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite smoke loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            normalizer.update(states)
            obs_batch.clear()
            action_batch.clear()
            reward_batch.clear()
    env.close()
    print(f"Completed {args.total_steps} stub steps and optimizer updates.")


if __name__ == "__main__":
    main()
