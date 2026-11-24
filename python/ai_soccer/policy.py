"""Policy network: CleanRL-style separate actor and critic MLPs.

The actor maps a stacked Observation to 11 logits: 9 movement options then
2 Kick options (no / yes). Only the actor is exported for Rust inference.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .config import NetworkConfig

HEAD_SIZES = (9, 2)  # movement, Kick

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "elu": nn.ELU,
    "identity": nn.Identity,
}


def _layer(i: int, o: int, std: float) -> nn.Linear:
    layer = nn.Linear(i, o)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


def _mlp(obs_len: int, network: NetworkConfig, out: int, out_std: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = obs_len
    for h in network.hidden:
        layers += [_layer(prev, h, np.sqrt(2)), _ACTIVATIONS[network.activation]()]
        prev = h
    layers.append(_layer(prev, out, out_std))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_len: int, network: NetworkConfig):
        super().__init__()
        self.obs_len = obs_len
        self.network = network
        self.actor = _mlp(obs_len, network, sum(HEAD_SIZES), 0.01)
        self.critic = _mlp(obs_len, network, 1, 1.0)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def dists(self, obs: torch.Tensor) -> list[Categorical]:
        logits = self.actor(obs)
        return [Categorical(logits=chunk) for chunk in torch.split(logits, HEAD_SIZES, dim=-1)]

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Sampled Actions, int64 `[..., 2]` (movement, Kick)."""
        return torch.stack([d.sample() for d in self.dists(obs)], dim=-1)

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        """(log-prob, entropy, value) of `actions` `[B, 2]` under the Policy."""
        ds = self.dists(obs)
        logp = sum(d.log_prob(actions[:, i]) for i, d in enumerate(ds))
        ent = sum(d.entropy() for d in ds)
        return logp, ent, self.value(obs)

    def sample_with_value(self, obs: torch.Tensor):
        """(actions, log-prob, value) for a rollout step."""
        ds = self.dists(obs)
        a = torch.stack([d.sample() for d in ds], dim=-1)
        logp = sum(d.log_prob(a[..., i]) for i, d in enumerate(ds))
        return a, logp, self.value(obs)


def load_policy(obs_len: int, network: NetworkConfig, state: dict, device, *, actor_only: bool = False) -> ActorCritic:
    """An ActorCritic on `device` in eval mode, loaded from `state`: a whole
    net's state dict, or with `actor_only` just the actor's."""
    net = ActorCritic(obs_len, network).to(device)
    (net.actor if actor_only else net).load_state_dict(state)
    net.eval()
    return net
