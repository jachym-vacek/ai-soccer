"""Lineup: which Agent plays each Team in each Match of a batch.

Every Agent is asked for Actions once per Decision Step, for all of its
seats at once, in the order the Agents were first seated. That keeps
env-wide Agents (Random, Scripted Bot) to one env call per step, and keeps
torch's random stream consumed in a deterministic order.

The learning Policy is a special Agent: Lineup never calls it, only reports
its seats in `learner_mask`, because training samples it over the whole
batch itself (it also needs log-probs and values).
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
import torch

HOME, AWAY = 0, 1


class Agent(Protocol):
    def act(self, env, obs, seats: np.ndarray) -> np.ndarray:
        """Actions int64 `[k, 2]` (movement, Kick) for `seats` int64 `[k, 2]`
        of (Match, Player), given their Observations `[k, obs_len]` (numpy,
        or a torch tensor when the caller's Observations are one)."""
        ...


class Lineup:
    def __init__(self, n_matches: int, team_size: int, learner: object | None = None):
        self.n, self.team_size, self.learner = n_matches, team_size, learner
        self._agents: list[object] = []  # first-seated order
        self._table = np.full((n_matches, 2), -1, dtype=np.int64)  # agent index per (Match, side)
        self._groups: list[tuple[object, np.ndarray]] | None = None
        self._mask: np.ndarray | None = None

    def seat(self, matches, side: int, agents: object | Sequence[object]) -> None:
        """Put `agents` (one Agent, or one per Match) on `side` of `matches`."""
        matches = np.asarray(matches, dtype=np.int64).reshape(-1)
        if not isinstance(agents, (list, tuple)):
            agents = [agents] * len(matches)
        if len(agents) != len(matches):
            raise ValueError(f"{len(agents)} Agents for {len(matches)} Matches")
        for m, agent in zip(matches, agents):
            self._table[m, side] = self._index(agent)
        self._groups = self._mask = None

    def agent(self, match: int, side: int) -> object:
        return self._agents[self._table[match, side]]

    def act(self, env, obs) -> tuple[np.ndarray, np.ndarray]:
        """Actions int64 `[n, players, 2]` for every non-learner seat (learner
        seats are left 0) and `learner_mask` bool `[n, players]`."""
        if self._groups is None:
            self._regroup()
        actions = np.zeros((self.n, 2 * self.team_size, 2), dtype=np.int64)
        for agent, seats in self._groups:
            actions[seats[:, 0], seats[:, 1]] = agent.act(env, _gather(obs, seats), seats)
        return actions, self._mask

    def _index(self, agent: object) -> int:
        for i, a in enumerate(self._agents):
            if a is agent:
                return i
        self._agents.append(agent)
        return len(self._agents) - 1

    def _regroup(self) -> None:
        if (self._table < 0).any():
            raise ValueError("every Match needs an Agent on both sides; some seats are empty")
        # Forget Agents no longer seated (keeping the others' order), so a
        # long run doesn't hold on to every Policy it ever seated.
        used = np.unique(self._table)
        self._agents = [self._agents[i] for i in used]
        self._table = np.searchsorted(used, self._table)
        ts = self.team_size
        # Player p of Match m sits on side p // ts; rows in (Match, Player) order.
        player_agent = np.repeat(self._table, ts, axis=1)  # [n, players]
        self._mask = np.zeros(player_agent.shape, dtype=bool)
        self._groups = []
        for i, agent in enumerate(self._agents):
            here = player_agent == i
            if agent is self.learner:
                self._mask |= here
            elif here.any():
                self._groups.append((agent, np.argwhere(here)))


def _gather(obs, seats: np.ndarray):
    if isinstance(obs, torch.Tensor):
        idx = torch.from_numpy(seats).to(obs.device)
        return obs[idx[:, 0], idx[:, 1]]
    return obs[seats[:, 0], seats[:, 1]]
