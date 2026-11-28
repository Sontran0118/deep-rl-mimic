"""DeepMimic-style separate policy and value networks (paper section 5.2)."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.distributions import Independent, Normal


def _mlp(input_dim: int, output_dim: int) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(input_dim, 1024), nn.ReLU(),
                        nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, output_dim))
    nn.init.orthogonal_(net[-1].weight, gain=0.01)
    nn.init.zeros_(net[-1].bias)
    return net


class PolicyNet(nn.Module):
    """Gaussian policy with fixed per-action standard deviation in radians."""

    def __init__(self, obs_dim=197, action_dim=36, std=0.05):
        super().__init__()
        if not math.isfinite(std) or std <= 0:
            raise ValueError("std must be positive and finite")
        self.net = _mlp(obs_dim, action_dim)
        self.register_buffer("log_std", torch.full((action_dim,), math.log(std)))

    def forward(self, obs):
        mean = self.net(obs)
        return Independent(Normal(mean, self.log_std.exp().expand_as(mean)), 1)


class ValueNet(nn.Module):
    def __init__(self, obs_dim=197):
        super().__init__()
        self.net = _mlp(obs_dim, 1)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


class ObservationNormalizer(nn.Module):
    """Running population moments; call update only during training.

    Buffers are included in state_dict, so they can travel with a checkpoint.
    Forward never modifies the statistics, including during evaluation.
    """

    def __init__(self, obs_dim=197, epsilon=1e-8, clip=10.0):
        super().__init__()
        self.epsilon, self.clip = float(epsilon), float(clip)
        self.register_buffer("mean", torch.zeros(obs_dim, dtype=torch.float64))
        self.register_buffer("m2", torch.zeros(obs_dim, dtype=torch.float64))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, observations):
        x = torch.as_tensor(observations, device=self.mean.device, dtype=torch.float64)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2 or x.shape[-1] != self.mean.numel() or x.shape[0] == 0:
            raise ValueError("observations must have shape (batch, obs_dim)")
        if not torch.isfinite(x).all():
            raise ValueError("observations must be finite")
        n = x.shape[0]
        batch_mean = x.mean(dim=0)
        batch_m2 = ((x - batch_mean) ** 2).sum(dim=0)
        total = self.count + n
        delta = batch_mean - self.mean
        self.m2.add_(batch_m2 + delta.square() * self.count * n / total)
        self.mean.add_(delta * n / total)
        self.count.copy_(total)

    def forward(self, obs):
        if self.count.item() < 2:
            return obs
        mean = self.mean.to(dtype=obs.dtype)
        variance = (self.m2 / self.count).to(dtype=obs.dtype)
        return ((obs - mean) / torch.sqrt(variance + self.epsilon)).clamp(-self.clip, self.clip)
