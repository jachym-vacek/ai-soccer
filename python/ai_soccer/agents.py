"""Agents usable in Python Matches: Policy, Scripted Bot, Random.

`act(env, obs, seats)` gets the Observations `[k, obs_len]` of `seats`
int64 `[k, 2]` (Match, Player) of `env` and returns their Actions
`int64 [k, 2]` (movement, Kick), in each Player's mirrored frame. A Lineup
calls each Agent once per Decision Step with all of its seats.
"""

from __future__ import annotations

import numpy as np
import torch

from .policy import ActorCritic


class RandomAgent:
    name = "random"

    def act(self, env, obs, seats) -> np.ndarray:
        return env.random_actions()[seats[:, 0], seats[:, 1]]


class ScriptedBotAgent:
    name = "scripted_bot"

    def act(self, env, obs, seats) -> np.ndarray:
        return env.scripted_bot_actions()[seats[:, 0], seats[:, 1]]


class PolicyAgent:
    """Samples Actions from a Policy (stochastic, as trained)."""

    def __init__(self, net: ActorCritic, device: str | torch.device = "cpu", name: str = "policy"):
        self.net, self.device, self.name = net, torch.device(device), name

    def act(self, env, obs, seats) -> np.ndarray:
        x = torch.as_tensor(obs, device=self.device)
        with torch.no_grad():
            return self.net.act(x).cpu().numpy()
