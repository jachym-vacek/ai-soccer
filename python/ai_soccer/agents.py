"""Agents usable in Python Matches: Policy, Scripted Bot, Random.

`act(env, obs, matches, players)` gets the Observations `[m, k, obs_len]` of
the given `players` in the given `matches` of `env` and returns their Actions
`int64 [m, k, 2]` (movement, Kick), in each Player's mirrored frame.
"""

from __future__ import annotations

import numpy as np
import torch

from .policy import ActorCritic


class RandomAgent:
    name = "random"

    def act(self, env, obs, matches, players) -> np.ndarray:
        return env.random_actions()[np.ix_(matches, players)]


class ScriptedBotAgent:
    name = "scripted_bot"

    def act(self, env, obs, matches, players) -> np.ndarray:
        return env.scripted_bot_actions()[np.ix_(matches, players)]


class PolicyAgent:
    """Samples Actions from a Policy (stochastic, as trained)."""

    def __init__(self, net: ActorCritic, device: str | torch.device = "cpu", name: str = "policy"):
        self.net, self.device, self.name = net, torch.device(device), name

    def act(self, env, obs, matches, players) -> np.ndarray:
        x = torch.as_tensor(np.ascontiguousarray(obs), device=self.device)
        return self.net.act(x).cpu().numpy()
