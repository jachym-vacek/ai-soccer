"""Collecting Self-play rollouts: the learner plays Home in every Match, and
the Opponent Pool's draw plays Away (often the learner again)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .lineup import AWAY, HOME, Lineup
from .policy import ActorCritic
from .selfplay import OpponentPool


@dataclass
class Rollout:
    """`steps` Decision Steps of every Match. `[T, N, P]` buffers; `done[s]`
    marks Matches that restarted just before step `s`. Only Players where
    `mask` is set were played by the learner and are training samples."""

    obs: torch.Tensor  # [T, N, P, obs_len]
    act: torch.Tensor  # [T, N, P, 2]
    logp: torch.Tensor
    rew: torch.Tensor
    val: torch.Tensor
    done: torch.Tensor  # [T, N]
    mask: torch.Tensor  # bool
    next_obs: torch.Tensor  # [N, P, obs_len], for bootstrapping
    next_done: torch.Tensor  # [N]
    goals: int = 0
    matches_finished: int = 0
    seconds: float = 0.0


class RolloutCollector:
    """Steps `env` for `steps` Decision Steps per `collect()`, carrying the
    Matches, their Lineup and the last Observations across calls. Each
    ended Match gets a new opponent from `pool`. The returned Rollout's
    buffers are reused, so the next `collect()` overwrites them."""

    def __init__(self, env, net: ActorCritic, pool: OpponentPool, steps: int, device):
        self.env, self.net, self.pool, self.steps = env, net, pool, steps
        self.device = torch.device(device)
        N, P, O = env.n_matches, env.players_per_match, env.observation_len
        self.lineup = Lineup(N, env.team_size, learner=pool.learner)
        self.lineup.seat(np.arange(N), HOME, pool.learner)
        self._seat_away(np.arange(N))
        self._next_obs = torch.tensor(env.reset(), device=self.device)
        self._next_done = torch.zeros(N, device=self.device)
        T, d = steps, self.device
        self._obs = torch.zeros((T, N, P, O), device=d)
        self._act = torch.zeros((T, N, P, 2), dtype=torch.long, device=d)
        self._logp = torch.zeros((T, N, P), device=d)
        self._rew = torch.zeros((T, N, P), device=d)
        self._val = torch.zeros((T, N, P), device=d)
        self._done = torch.zeros((T, N), device=d)
        self._mask = torch.zeros((T, N, P), dtype=torch.bool, device=d)

    def collect(self) -> Rollout:
        t0 = time.perf_counter()
        env, goals, finished = self.env, 0, 0
        for step in range(self.steps):
            self._obs[step] = self._next_obs
            self._done[step] = self._next_done
            with torch.no_grad():
                a, logp, v = self.net.sample_with_value(self._next_obs)
            others, mask = self.lineup.act(env, self._next_obs)
            actions = np.where(mask[..., None], a.cpu().numpy(), others)
            self._mask[step] = torch.from_numpy(mask)
            self._act[step] = torch.from_numpy(actions)
            self._logp[step] = logp
            self._val[step] = v

            obs_np, rew_np, done_np, goals_np = env.step(actions)
            goals += int(goals_np.sum())
            self._rew[step] = torch.from_numpy(rew_np)
            self._next_obs = torch.tensor(obs_np, device=self.device)
            self._next_done = torch.tensor(done_np, dtype=torch.float32, device=self.device)
            if done_np.any():
                ended = np.nonzero(done_np)[0]
                finished += len(ended)
                self._seat_away(ended)
        return Rollout(
            obs=self._obs,
            act=self._act,
            logp=self._logp,
            rew=self._rew,
            val=self._val,
            done=self._done,
            mask=self._mask,
            next_obs=self._next_obs,
            next_done=self._next_done,
            goals=goals,
            matches_finished=finished,
            seconds=time.perf_counter() - t0,
        )

    def _seat_away(self, matches: np.ndarray) -> None:
        matches, agents = self.pool.draw(matches)
        self.lineup.seat(matches, AWAY, agents)
