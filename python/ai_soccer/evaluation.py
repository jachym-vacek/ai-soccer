"""Evaluation Matches: whole Matches between Agents, Goals counted by the Env.

Evaluate a Checkpoint of a run against Random and the Scripted Bot:

    uv run python -m ai_soccer.evaluation ../runs/my-run [--checkpoint ckpt_000100] [--matches 64]

or head-to-head against another Run's Checkpoint (default: its latest):

    uv run python -m ai_soccer.evaluation ../runs/a --vs ../runs/b [--vs-checkpoint ckpt_000100]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np
import torch

from .agents import PolicyAgent, RandomAgent, ScriptedBotAgent
from .config import Experiment
from .lineup import AWAY, HOME, Lineup
from .policy import load_policy
from .runs import Run

# The simulation sections that decide how a Match plays out; Rewards do not
# change the Goals the Env counts, and sensors are compared as Observations.
_MATCH_SECTIONS = ("physics", "rules")


def play_matches(exp: Experiment, pairings, seed: int) -> list[np.ndarray]:
    """Play one full Match per slot for each `(home_agent, away_agent, n)` in
    `pairings`, all in one batched env. Returns, per pairing, final scores
    `[n, 2]` (Home, Away). Each Agent is queried once per Decision Step."""
    total = sum(n for _, _, n in pairings)
    env = exp.make_env(total, seed=seed)
    lineup = Lineup(total, env.team_size)
    start = 0
    for h, a, n in pairings:
        lineup.seat(np.arange(start, start + n), HOME, h)
        lineup.seat(np.arange(start, start + n), AWAY, a)
        start += n

    scores = np.zeros((total, 2), dtype=np.int64)
    obs = env.reset()
    while True:
        actions, _ = lineup.act(env, obs)
        obs, _, done, goals = env.step(actions)
        scores += goals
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
    Home in the first half and Away in the second half. Runs on its own
    torch random stream (seeded by `seed`), so evaluating never shifts the
    caller's stream, e.g. training's."""
    if n_matches < 2:
        raise ValueError("evaluate needs n_matches >= 2 (one per side)")
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return _evaluate(exp, candidate, opponents, n_matches, seed)


def _evaluate(exp: Experiment, candidate, opponents: dict, n_matches: int, seed: int) -> dict[str, EvalResult]:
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


def _checkpoint_agent(run: Run, checkpoint: str | None, device: str) -> tuple[str, PolicyAgent]:
    name = checkpoint or run.latest()
    if name is None:
        raise FileNotFoundError(f"no Checkpoints in {run.dir / 'checkpoints'}")
    state = run.load_checkpoint(name, device)
    net = load_policy(state.obs_len, state.network, state.model, device)
    return name, PolicyAgent(net, device)


def evaluate_checkpoint(
    run_dir, checkpoint: str | None = None, n_matches: int = 64, seed: int = 0, device: str = "cpu"
) -> tuple[str, dict[str, EvalResult]]:
    """Play a run's Checkpoint (default: the latest) against Random and the
    Scripted Bot under the run's frozen config. Returns (Checkpoint name, results)."""
    run = Run.open(run_dir)
    name, agent = _checkpoint_agent(run, checkpoint, device)
    opponents = {"random": RandomAgent(), "scripted_bot": ScriptedBotAgent()}
    return name, evaluate(run.experiment, agent, opponents, n_matches, seed)


def head_to_head(
    run_dir,
    other_dir,
    checkpoint: str | None = None,
    other_checkpoint: str | None = None,
    n_matches: int = 512,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[tuple[str, str], EvalResult]:
    """One Run's Checkpoint against another Run's (each default: its latest)
    under the first Run's frozen config, Home and Away split evenly. Refuses
    Runs whose Matches play differently or whose Observations differ.
    Returns ((Checkpoint name, other Checkpoint name), result for the first)."""
    run, other = Run.open(run_dir), Run.open(other_dir)
    mine, theirs = run.experiment.sim, other.experiment.sim
    for section in _MATCH_SECTIONS:
        if mine.get(section) != theirs.get(section):
            raise ValueError(f"{run.dir} and {other.dir} have different {section} (Match rules differ)")
    if run.experiment.observation_spec != other.experiment.observation_spec:
        raise ValueError(f"{run.dir} and {other.dir} were trained on different Observations")
    name, agent = _checkpoint_agent(run, checkpoint, device)
    other_name, other_agent = _checkpoint_agent(other, other_checkpoint, device)
    res = evaluate(run.experiment, agent, {"other": other_agent}, n_matches, seed)
    return (name, other_name), res["other"]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate a Checkpoint against Random and the Scripted Bot, or against another Run's"
    )
    ap.add_argument("run_dir", help="run folder, e.g. ../runs/my-run")
    ap.add_argument("--checkpoint", help="Checkpoint name (default: latest), e.g. ckpt_000100")
    ap.add_argument("--matches", type=int, default=64, help="evaluation Matches per opponent")
    ap.add_argument("--vs", help="head-to-head against this Run folder's Checkpoint instead")
    ap.add_argument("--vs-checkpoint", help="the other Run's Checkpoint (default: its latest)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.vs:
        (name, other), r = head_to_head(
            args.run_dir, args.vs, args.checkpoint, args.vs_checkpoint, args.matches, args.seed, args.device
        )
        print(
            f"{name} vs {args.vs} {other}: win rate {r.win_rate:.3f} (W{r.wins} D{r.draws} L{r.losses}), "
            f"goals {r.goals_for}-{r.goals_against}"
        )
        return
    name, results = evaluate_checkpoint(args.run_dir, args.checkpoint, args.matches, args.seed, args.device)
    for opp, r in results.items():
        print(
            f"{name} vs {opp}: win rate {r.win_rate:.3f} (W{r.wins} D{r.draws} L{r.losses}), "
            f"goals {r.goals_for}-{r.goals_against}"
        )


if __name__ == "__main__":
    main()
