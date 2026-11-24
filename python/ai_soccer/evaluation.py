"""Evaluation Matches: whole Matches between Agents, Goal Rewards only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Experiment


def play_matches(exp: Experiment, pairings, seed: int) -> list[np.ndarray]:
    """Play one full Match per slot for each `(home_agent, away_agent, n)` in
    `pairings`, all in one batched env. Returns, per pairing, final scores
    `[n, 2]` (Home, Away). Each Agent is queried once per Decision Step."""
    total = sum(n for _, _, n in pairings)
    env = exp.make_env(total, seed=seed)
    env.set_shaping_scale(0.0)
    goal = exp.sim["rewards"]["goal"]
    if goal <= 0:
        raise ValueError("evaluation needs rewards.goal > 0 to detect Goals")
    ts = env.team_size
    home, away = list(range(ts)), list(range(ts, 2 * ts))

    # One (Agent, matches, players) entry per Agent and side, so each Agent
    # runs one batched forward per side per Decision Step.
    slots: dict[tuple[int, int], tuple[object, list[int], list[int]]] = {}
    start = 0
    for h, a, n in pairings:
        for side, (agent, players) in enumerate(((h, home), (a, away))):
            entry = slots.setdefault((id(agent), side), (agent, [], players))
            entry[1].extend(range(start, start + n))
        start += n
    plan = [(agent, np.array(m, dtype=np.int64), p) for agent, m, p in slots.values()]

    scores = np.zeros((total, 2), dtype=np.int64)
    obs = env.reset()
    actions = np.zeros((total, 2 * ts, 2), dtype=np.int64)
    while True:
        for agent, m, players in plan:
            sel = np.ix_(m, players)
            actions[sel] = agent.act(env, obs[sel], m, players)
        obs, rew, done = env.step(actions)
        scores[:, 0] += rew[:, 0] > 0.5 * goal
        scores[:, 1] += rew[:, 0] < -0.5 * goal
        if done.any():
            assert done.all(), "evaluation Matches all have the same length"
            break
    out, start = [], 0
    for _, _, n in pairings:
        out.append(scores[start : start + n])
        start += n
    return out


@dataclass
class EvalResult:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    goals_for: int = 0
    goals_against: int = 0
    scores: list[float] = field(default_factory=list)  # per Match: 1 / 0.5 / 0

    @property
    def win_rate(self) -> float:
        n = self.wins + self.draws + self.losses
        return self.wins / n if n else 0.0


def evaluate(exp: Experiment, candidate, opponents: dict, n_matches: int, seed: int) -> dict[str, EvalResult]:
    """`candidate` vs each named opponent over `n_matches` Matches, playing
    Home in the first half and Away in the second half."""
    if n_matches < 2:
        raise ValueError("evaluate needs n_matches >= 2 (one per side)")
    first = n_matches // 2
    pairings = []
    for opp in opponents.values():
        pairings += [(candidate, opp, first), (opp, candidate, n_matches - first)]
    results = play_matches(exp, pairings, seed)
    out = {}
    for i, name in enumerate(opponents):
        as_home, as_away = results[2 * i], results[2 * i + 1]
        mine = np.concatenate([as_home[:, 0], as_away[:, 1]])
        theirs = np.concatenate([as_home[:, 1], as_away[:, 0]])
        s = np.where(mine > theirs, 1.0, np.where(mine == theirs, 0.5, 0.0))
        out[name] = EvalResult(
            wins=int((s == 1).sum()),
            draws=int((s == 0.5).sum()),
            losses=int((s == 0).sum()),
            goals_for=int(mine.sum()),
            goals_against=int(theirs.sum()),
            scores=s.tolist(),
        )
    return out
