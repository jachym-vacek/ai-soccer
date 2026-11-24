"""Evaluation Matches: whole Matches between Agents, Goal Rewards only.

Evaluate a Checkpoint of a run against Random and the Scripted Bot:

    uv run python -m ai_soccer.evaluation ../runs/my-run [--checkpoint ckpt_000100] [--matches 64]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .agents import PolicyAgent, RandomAgent, ScriptedBotAgent
from .config import Experiment, NetworkConfig, load_experiment_file
from .policy import ActorCritic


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


def evaluate_checkpoint(
    run_dir, checkpoint: str | None = None, n_matches: int = 64, seed: int = 0, device: str = "cpu"
) -> tuple[str, dict[str, EvalResult]]:
    """Play a run's Checkpoint (default: the latest) against Random and the
    Scripted Bot under the run's frozen config. Returns (Checkpoint name, results)."""
    run_dir = Path(run_dir)
    ckpts = sorted((run_dir / "checkpoints").glob("ckpt_*.pt"))
    if checkpoint is None:
        if not ckpts:
            raise FileNotFoundError(f"no Checkpoints in {run_dir / 'checkpoints'}")
        path = ckpts[-1]
    else:
        path = run_dir / "checkpoints" / f"{checkpoint}.pt"
    exp = load_experiment_file(run_dir / "config.toml")
    state = torch.load(path, map_location=device, weights_only=True)
    net = ActorCritic(state["obs_len"], NetworkConfig(**state["network"])).to(device)
    net.load_state_dict(state["model"])
    net.eval()
    opponents = {"random": RandomAgent(), "scripted_bot": ScriptedBotAgent()}
    return path.stem, evaluate(exp, PolicyAgent(net, device), opponents, n_matches, seed)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a Checkpoint against Random and the Scripted Bot")
    ap.add_argument("run_dir", help="run folder, e.g. ../runs/my-run")
    ap.add_argument("--checkpoint", help="Checkpoint name (default: latest), e.g. ckpt_000100")
    ap.add_argument("--matches", type=int, default=64, help="evaluation Matches per opponent")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    name, results = evaluate_checkpoint(args.run_dir, args.checkpoint, args.matches, args.seed, args.device)
    for opp, r in results.items():
        print(
            f"{name} vs {opp}: win rate {r.win_rate:.3f} (W{r.wins} D{r.draws} L{r.losses}), "
            f"goals {r.goals_for}-{r.goals_against}"
        )


if __name__ == "__main__":
    main()
