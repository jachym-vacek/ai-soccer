"""PPO Self-play training (docs/SPEC.md §4).

Adapted from CleanRL's single-file `ppo.py` (multi-discrete Action head,
GAE, clipped surrogate and value loss, entropy bonus, advantage
normalisation, global grad clipping, linear LR annealing), extended for
Self-play:

- The learner plays every Home Player. Each Match's Away side is drawn by
  the Matchmaker when the Match starts: the latest Policy (then both sides'
  experience is trained on), a past Checkpoint, or the Scripted Bot.
- Every `checkpoint_interval` PPO iterations a Checkpoint is written (PyTorch
  state + Rust weight file), added to the Opponent Pool, and rated with Elo
  from evaluation Matches.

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
import soccer_core
import torch
from torch import nn

from .agents import PolicyAgent, RandomAgent, ScriptedBotAgent
from .config import Experiment, load_experiment_file
from .evaluation import evaluate
from .files import write_atomic
from .policy import ActorCritic, load_policy
from .selfplay import LATEST, SCRIPTED_BOT, Matchmaker, Ratings, shaping_scale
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
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.toml").write_text(exp.resolved_toml(), encoding="utf-8")

    random.seed(t.seed)
    np.random.seed(t.seed)
    torch.manual_seed(t.seed)
    torch.set_num_threads(t.torch_threads)
    device = resolve_device(t.device)
    rng = np.random.default_rng(t.seed)

    env = exp.make_env(t.matches, seed=t.seed)
    N, P, O, ts = env.n_matches, env.players_per_match, env.observation_len, env.team_size
    T = t.rollout_steps
    steps_per_iter = N * P * T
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
    mm = Matchmaker(sp, rng)
    ratings = Ratings(sp.elo_initial, sp.elo_k, anchor="random")
    ratings.add("random")
    ratings.add("scripted_bot")
    rating_meta: dict[str, dict] = {}
    pool: list[dict] = []  # actor state dicts (CPU) of past Checkpoints
    pool_names: list[str] = []
    opponents: dict[int, ActorCritic] = {}
    refresh_past = False
    writer = SummaryWriter(str(run_dir / "tb"))

    def pool_policy(i: int) -> ActorCritic:
        return load_policy(O, exp.network, pool[i], device, actor_only=True)

    obs_buf = torch.zeros((T, N, P, O), device=device)
    act_buf = torch.zeros((T, N, P, 2), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, N, P), device=device)
    rew_buf = torch.zeros((T, N, P), device=device)
    val_buf = torch.zeros((T, N, P), device=device)
    done_buf = torch.zeros((T, N), device=device)
    mask_buf = torch.zeros((T, N, P), dtype=torch.bool, device=device)

    assign = mm.sample(N)
    next_obs = torch.tensor(env.reset(), device=device)
    next_done = torch.zeros(N, device=device)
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

        # Re-draw the active past opponents only when the pool grows: Matches
        # keep their opponent until they end, so re-drawing every iteration
        # would pile up many distinct (slow, small-batch) opponent forwards.
        if refresh_past:
            refresh_past = False
            k = min(sp.past_opponents_active, len(pool))
            mm.set_active_past(sorted(rng.choice(len(pool), size=k, replace=False).tolist()))
        needed = set(mm.active_past) | {int(i) for i in assign if i >= 0}
        opponents = {i: opponents.get(i) or pool_policy(i) for i in needed}

        goals = 0
        matches_finished = 0
        for step in range(T):
            obs_buf[step] = next_obs
            done_buf[step] = next_done
            mask = np.ones((N, P), dtype=bool)
            mask[:, ts:] = (assign == LATEST)[:, None]
            mask_buf[step] = torch.from_numpy(mask)

            with torch.no_grad():
                a, logp, v = net.sample_with_value(next_obs)
            actions = a.cpu().numpy()
            bot = assign == SCRIPTED_BOT
            if bot.any():
                actions[bot, ts:] = env.scripted_bot_actions()[bot, ts:]
            for oid in np.unique(assign[assign >= 0]):
                m = np.nonzero(assign == oid)[0]
                actions[m, ts:] = opponents[int(oid)].act(next_obs[m, ts:]).cpu().numpy()
            act_buf[step] = torch.from_numpy(actions)
            logp_buf[step] = logp
            val_buf[step] = v

            before = env.scores()
            obs_np, rew_np, done_np = env.step(actions)
            goals += goals_scored(before, env.scores(), env.previous_scores(), done_np)
            rew_buf[step] = torch.from_numpy(rew_np)
            next_obs = torch.tensor(obs_np, device=device)
            next_done = torch.tensor(done_np, dtype=torch.float32, device=device)
            if done_np.any():
                ended = np.nonzero(done_np)[0]
                matches_finished += len(ended)
                assign[ended] = mm.sample(len(ended))
        global_steps += steps_per_iter
        rollout_seconds = time.perf_counter() - t_iter

        # GAE over [T, N, P]; a Match ending cuts every Player's trajectory.
        with torch.no_grad():
            next_value = net.value(next_obs)
            adv = torch.zeros_like(rew_buf)
            last = torch.zeros((N, P), device=device)
            for s in reversed(range(T)):
                if s == T - 1:
                    nonterminal, nv = 1.0 - next_done, next_value
                else:
                    nonterminal, nv = 1.0 - done_buf[s + 1], val_buf[s + 1]
                nonterminal = nonterminal[:, None]
                delta = rew_buf[s] + t.gamma * nv * nonterminal - val_buf[s]
                last = delta + t.gamma * t.gae_lambda * nonterminal * last
                adv[s] = last
            ret = adv + val_buf

        m = mask_buf
        b_obs, b_act, b_logp = obs_buf[m], act_buf[m], logp_buf[m]
        b_adv, b_ret, b_val = adv[m], ret[m], val_buf[m]
        B = b_obs.shape[0]
        learner_samples += B
        mb = max(1, B // t.minibatches)
        clipfracs = []
        for _ in range(t.update_epochs):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                new_logp, ent, new_v = net.evaluate(b_obs[idx], b_act[idx])
                logratio = new_logp - b_logp[idx]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > t.clip_coef).float().mean().item())
                a_mb = b_adv[idx]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg_loss = torch.max(-a_mb * ratio, -a_mb * ratio.clamp(1 - t.clip_coef, 1 + t.clip_coef)).mean()
                if t.clip_vloss:
                    v_clipped = b_val[idx] + (new_v - b_val[idx]).clamp(-t.clip_coef, t.clip_coef)
                    v_loss = 0.5 * torch.max((new_v - b_ret[idx]) ** 2, (v_clipped - b_ret[idx]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((new_v - b_ret[idx]) ** 2).mean()
                ent_loss = ent.mean()
                loss = pg_loss - t.ent_coef * ent_loss + t.vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), t.max_grad_norm)
                opt.step()
            if t.target_kl > 0 and approx_kl > t.target_kl:
                break

        iter_seconds = time.perf_counter() - t_iter
        loop_seconds += iter_seconds
        if it % t.log_interval == 0:
            y, yh = b_ret, b_val
            var_y = y.var()
            explained = float("nan") if var_y == 0 else (1 - (y - yh).var() / var_y).item()
            g = global_steps
            writer.add_scalar("charts/learning_rate", lr, g)
            writer.add_scalar("charts/shaping_scale", scale, g)
            writer.add_scalar("charts/pool_size", len(pool), g)
            writer.add_scalar("rollout/mean_learner_reward", rew_buf[m].mean().item(), g)
            writer.add_scalar("rollout/goals_per_match", goals / max(1e-9, N * T / steps_per_match(exp)), g)
            writer.add_scalar("rollout/matches_finished", matches_finished, g)
            writer.add_scalar("losses/value_loss", v_loss.item(), g)
            writer.add_scalar("losses/policy_loss", pg_loss.item(), g)
            writer.add_scalar("losses/entropy", ent_loss.item(), g)
            writer.add_scalar("losses/approx_kl", approx_kl.item(), g)
            writer.add_scalar("losses/clipfrac", float(np.mean(clipfracs)), g)
            writer.add_scalar("losses/explained_variance", explained, g)
            writer.add_scalar("perf/decision_steps_per_second", steps_per_iter / iter_seconds, g)
            writer.add_scalar("perf/learner_samples_per_second", B / iter_seconds, g)
            writer.add_scalar("perf/rollout_fraction", rollout_seconds / iter_seconds, g)

        if it % sp.checkpoint_interval == 0:
            name = f"ckpt_{it:06d}"
            checkpoint = {
                "iteration": it,
                "decision_steps": global_steps,
                "obs_len": O,
                "network": dataclasses.asdict(exp.network),
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
            }
            write_atomic(ckpt_dir / f"{name}.pt", lambda tmp: torch.save(checkpoint, tmp))
            export_policy(net, ckpt_dir / f"{name}.policy.bin")

            opps: dict[str, object] = {"random": RandomAgent(), "scripted_bot": ScriptedBotAgent()}
            recent = list(range(max(0, len(pool) - sp.eval_recent), len(pool)))
            older = [i for i in range(len(pool)) if i not in recent]
            if older:
                recent.append(int(rng.choice(older)))
            for i in recent:
                opps[pool_names[i]] = PolicyAgent(pool_policy(i), device)
            net.eval()
            results = evaluate(exp, PolicyAgent(net, device), opps, sp.eval_matches, seed=t.seed + it)
            net.train()
            ratings.add(name, ratings[pool_names[-1]] if pool_names else None)
            for opp_name, r in results.items():
                for s in r.scores:
                    ratings.record(name, opp_name, s)
            wall = time.perf_counter() - t_start
            rating_meta[name] = {
                "iteration": it,
                "decision_steps": global_steps,
                "wall_seconds": round(wall, 1),
                "win_rate_vs_random": results["random"].win_rate,
                "win_rate_vs_scripted_bot": results["scripted_bot"].win_rate,
            }
            ratings.save(run_dir / "ratings.json", extra=rating_meta)
            pool.append({k: v.detach().cpu().clone() for k, v in net.actor.state_dict().items()})
            pool_names.append(name)
            refresh_past = True

            g = global_steps
            for opp in ("random", "scripted_bot"):
                r = results[opp]
                writer.add_scalar(f"eval/win_rate_vs_{opp}", r.win_rate, g)
                writer.add_scalar(f"eval/goal_diff_vs_{opp}", (r.goals_for - r.goals_against) / len(r.scores), g)
            writer.add_scalar("ratings/latest_checkpoint", ratings[name], g)
            writer.add_scalar("ratings/scripted_bot", ratings["scripted_bot"], g)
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


def eval_summary(r) -> str:
    """One opponent's evaluation result for the log line, e.g.
    `W120/D6/L2 (372-15, +2.80/match)`."""
    n = max(1, r.wins + r.draws + r.losses)
    diff = (r.goals_for - r.goals_against) / n
    return f"W{r.wins}/D{r.draws}/L{r.losses} ({r.goals_for}-{r.goals_against}, {diff:+.2f}/match)"


def goals_scored(before, after, ended, done) -> int:
    """Goals scored in one Decision Step, from Scores `[n, 2]` before and
    after it. A Match that ended (`done`) has restarted at 0-0, so its Goals
    are counted against the Score it `ended` with."""
    final = np.where(done[:, None], ended, after).astype(np.int64)
    return int((final - before).sum())


def steps_per_match(exp: Experiment) -> float:
    """Decision Steps in one full Match."""
    rules = exp.sim["rules"]
    return rules["match_seconds"] * soccer_core.TICKS_PER_SECOND / rules["decision_interval_ticks"]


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
