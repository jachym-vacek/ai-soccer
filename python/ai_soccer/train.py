"""PPO Self-play training (docs/SPEC.md §4).

Adapted from CleanRL's single-file `ppo.py` (multi-discrete Action head,
GAE, clipped surrogate and value loss, entropy bonus, advantage
normalisation, global grad clipping, linear LR annealing), extended for
Self-play:

- The learner plays every Home Player. Each Match's Away side is drawn from
  the Opponent Pool when the Match starts: the latest Policy (then both
  sides' experience is trained on), a past Checkpoint, or the Scripted Bot.
- Every `checkpoint_interval` PPO iterations a Checkpoint is written (PyTorch
  state + Rust weight file), added to the Opponent Pool, and rated with Elo
  from evaluation Matches.

Each PPO iteration: refresh the Opponent Pool, collect a rollout
(`rollout.py`), run the PPO update (`ppo.py`), maybe Checkpoint and rate.

    uv run python -m ai_soccer.train ../configs/1v1.toml --name my-run
    uv run python -m ai_soccer.train ../configs/2v2.toml --name my-2v2 \
        --init-from ../runs/my-run/checkpoints/ckpt_001520.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .agents import PolicyAgent
from .config import Experiment, load_experiment_file
from .evaluation import EvalResult, evaluate
from .files import write_atomic
from .policy import ActorCritic, load_policy
from .ppo import ppo_update
from .rollout import RolloutCollector
from .selfplay import OpponentPool, Ratings, shaping_scale
from .weights import export_policy

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TrainResult:
    iterations: int
    decision_steps: int  # all Players in the training env
    decision_steps_per_second: float  # per Player, full loop (rollout + update)
    learner_samples_per_second: float
    wall_seconds: float
    net: ActorCritic


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training.device = 'cuda' but CUDA is not available")
    return torch.device(name)


def log_line(msg: str) -> None:
    """Print and flush, so a log redirected to a file can be followed live."""
    print(msg, flush=True)


def train(
    exp: Experiment,
    run_dir,
    max_iterations: int | None = None,
    log=log_line,
    init_from: str | Path | None = None,
) -> TrainResult:
    """Run PPO Self-play into `run_dir`. `init_from`: a Checkpoint `.pt`
    (e.g. of a smaller Team size: Observation size is Team-size independent)
    whose network weights, not optimizer state, the learner starts from."""
    from torch.utils.tensorboard import SummaryWriter

    t, sp = exp.training, exp.selfplay
    run_dir = Path(run_dir)
    if (run_dir / "config.toml").exists():
        raise FileExistsError(f"{run_dir} already holds a run; pick a new name")
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.toml").write_text(exp.resolved_toml(), encoding="utf-8")

    random.seed(t.seed)
    np.random.seed(t.seed)
    torch.manual_seed(t.seed)
    torch.set_num_threads(t.torch_threads)
    device = resolve_device(t.device)
    rng = np.random.default_rng(t.seed)

    env = exp.make_env(t.matches, seed=t.seed)
    N, P, O = env.n_matches, env.players_per_match, env.observation_len
    steps_per_iter = N * P * t.rollout_steps
    num_iterations = max(1, t.total_decision_steps // steps_per_iter)
    if max_iterations is not None:
        num_iterations = min(num_iterations, max_iterations)

    net = ActorCritic(O, exp.network).to(device)
    if init_from is not None:
        state = torch.load(init_from, map_location=device, weights_only=True)
        if state["obs_len"] != O or state["network"] != dataclasses.asdict(exp.network):
            raise ValueError(f"{init_from} has a different Observation length or network than this run")
        net.load_state_dict(state["model"])
        (run_dir / "init_from.txt").write_text(str(init_from) + "\n", encoding="utf-8")
    opt = torch.optim.Adam(net.parameters(), lr=t.learning_rate, eps=1e-5)
    pool = OpponentPool(
        sp,
        rng,
        N,
        learner=PolicyAgent(net, device, name="latest"),
        load=lambda s: PolicyAgent(load_policy(O, exp.network, s, device, actor_only=True), device),
    )
    ratings = Ratings(sp.elo_initial, sp.elo_k, anchor="random")
    ratings.add("random")
    ratings.add("scripted_bot")
    rating_meta: dict[str, dict] = {}
    writer = SummaryWriter(str(run_dir / "tb"))
    collector = RolloutCollector(env, net, pool, t.rollout_steps, device)

    global_steps = 0
    loop_seconds = 0.0
    learner_samples = 0
    t_start = time.perf_counter()
    for it in range(1, num_iterations + 1):
        t_iter = time.perf_counter()
        progress = (it - 1) / num_iterations
        lr = t.learning_rate * (1.0 - progress if t.anneal_lr else 1.0)
        opt.param_groups[0]["lr"] = lr
        scale = shaping_scale(progress, t.shaping_anneal_start, t.shaping_anneal_end)
        env.set_shaping_scale(scale)
        pool.refresh()

        rollout = collector.collect()
        global_steps += steps_per_iter
        loss = ppo_update(net, opt, rollout, t)
        learner_samples += loss.learner_samples
        iter_seconds = time.perf_counter() - t_iter
        loop_seconds += iter_seconds

        if it % t.log_interval == 0:
            matches_worth = N * t.rollout_steps / env.decision_steps_per_match
            scalars = {
                "charts/learning_rate": lr,
                "charts/shaping_scale": scale,
                "charts/pool_size": len(pool),
                "rollout/mean_learner_reward": loss.mean_learner_reward,
                "rollout/goals_per_match": rollout.goals / max(1e-9, matches_worth),
                "rollout/matches_finished": rollout.matches_finished,
                "losses/value_loss": loss.value_loss,
                "losses/policy_loss": loss.policy_loss,
                "losses/entropy": loss.entropy,
                "losses/approx_kl": loss.approx_kl,
                "losses/clipfrac": loss.clipfrac,
                "losses/explained_variance": loss.explained_variance,
                "perf/decision_steps_per_second": steps_per_iter / iter_seconds,
                "perf/learner_samples_per_second": loss.learner_samples / iter_seconds,
                "perf/rollout_fraction": rollout.seconds / iter_seconds,
            }
            for key, value in scalars.items():
                writer.add_scalar(key, value, global_steps)

        if it % sp.checkpoint_interval == 0:
            name = f"ckpt_{it:06d}"
            wall = time.perf_counter() - t_start
            results = checkpoint_and_rate(
                name, it, global_steps, wall, exp, run_dir, net, opt, pool, ratings, rating_meta, device
            )
            for opp in ("random", "scripted_bot"):
                r = results[opp]
                writer.add_scalar(f"eval/win_rate_vs_{opp}", r.win_rate, global_steps)
                diff = (r.goals_for - r.goals_against) / len(r.scores)
                writer.add_scalar(f"eval/goal_diff_vs_{opp}", diff, global_steps)
            writer.add_scalar("ratings/latest_checkpoint", ratings[name], global_steps)
            writer.add_scalar("ratings/scripted_bot", ratings["scripted_bot"], global_steps)
            log(
                f"[{wall:7.1f}s] it {it}/{num_iterations} {name}: elo {ratings[name]:.0f}, "
                f"vs random {eval_summary(results['random'])}, vs bot {eval_summary(results['scripted_bot'])}, "
                f"{steps_per_iter / iter_seconds:,.0f} steps/s"
            )

    writer.close()
    return TrainResult(
        iterations=num_iterations,
        decision_steps=global_steps,
        decision_steps_per_second=global_steps / loop_seconds if loop_seconds else 0.0,
        learner_samples_per_second=learner_samples / loop_seconds if loop_seconds else 0.0,
        wall_seconds=time.perf_counter() - t_start,
        net=net,
    )


def checkpoint_and_rate(
    name: str,
    iteration: int,
    decision_steps: int,
    wall_seconds: float,
    exp: Experiment,
    run_dir: Path,
    net: ActorCritic,
    opt: torch.optim.Optimizer,
    pool: OpponentPool,
    ratings: Ratings,
    rating_meta: dict[str, dict],
    device,
) -> dict[str, EvalResult]:
    """Write Checkpoint `name` (PyTorch state + Rust weight file), rate it
    with Elo from evaluation Matches against the Pool's evaluation opponents,
    save `ratings.json`, then add the Checkpoint to the Opponent Pool."""
    ckpt_dir = run_dir / "checkpoints"
    checkpoint = {
        "iteration": iteration,
        "decision_steps": decision_steps,
        "obs_len": net.obs_len,
        "network": dataclasses.asdict(exp.network),
        "model": net.state_dict(),
        "optimizer": opt.state_dict(),
    }
    write_atomic(ckpt_dir / f"{name}.pt", lambda tmp: torch.save(checkpoint, tmp))
    export_policy(net, ckpt_dir / f"{name}.policy.bin")

    opps = pool.eval_opponents()
    net.eval()
    sp, seed = exp.selfplay, exp.training.seed + iteration
    results = evaluate(exp, PolicyAgent(net, device), opps, sp.eval_matches, seed=seed)
    net.train()
    ratings.add(name, ratings[pool.names[-1]] if pool.names else None)
    for opp_name, r in results.items():
        for s in r.scores:
            ratings.record(name, opp_name, s)
    rating_meta[name] = {
        "iteration": iteration,
        "decision_steps": decision_steps,
        "wall_seconds": round(wall_seconds, 1),
        "win_rate_vs_random": results["random"].win_rate,
        "win_rate_vs_scripted_bot": results["scripted_bot"].win_rate,
    }
    ratings.save(run_dir / "ratings.json", extra=rating_meta)
    pool.add(name, {k: v.detach().cpu().clone() for k, v in net.actor.state_dict().items()})
    return results


def eval_summary(r) -> str:
    """One opponent's evaluation result for the log line, e.g.
    `W120/D6/L2 (372-15, +2.80/match)`."""
    n = max(1, r.wins + r.draws + r.losses)
    diff = (r.goals_for - r.goals_against) / n
    return f"W{r.wins}/D{r.draws}/L{r.losses} ({r.goals_for}-{r.goals_against}, {diff:+.2f}/match)"


def main() -> None:
    ap = argparse.ArgumentParser(description="PPO Self-play training")
    ap.add_argument("config", help="experiment TOML file")
    ap.add_argument("--name", required=True, help="run name: writes runs/<name>/")
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], help="override training.device")
    ap.add_argument("--max-iterations", type=int)
    ap.add_argument("--init-from", help="warm-start from this Checkpoint's weights (.pt), e.g. of a smaller Team size")
    args = ap.parse_args()
    exp = load_experiment_file(args.config)
    if args.device:
        exp.training.device = args.device
    res = train(exp, Path(args.runs_dir) / args.name, max_iterations=args.max_iterations, init_from=args.init_from)
    print(
        f"done: {res.iterations} iterations, {res.decision_steps:,} Decision Steps in "
        f"{res.wall_seconds:.0f}s; full loop {res.decision_steps_per_second:,.0f} Decision Steps/s "
        f"({res.learner_samples_per_second:,.0f} learner samples/s)"
    )


if __name__ == "__main__":
    main()
