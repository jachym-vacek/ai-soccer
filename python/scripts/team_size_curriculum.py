"""Team-size curriculum experiment (#31): does stepping up Team sizes give a
better 5v5 Policy than training 5v5 from scratch on the same compute?

Runs, one after another, into `runs/team-size-curriculum/`:

    3v3      warm-started from --source (the 2v2 Run's final Checkpoint)
    4v4      warm-started from 3v3's final Checkpoint
    5v5      warm-started from 4v4's final Checkpoint
    scratch  5v5 from scratch, with the budget of the three steps above

then evaluates the two 5v5 arms' final (latest) Checkpoints head-to-head and
against the 5v5 Scripted Bot Team, and writes `results.json`. Each Run's log
goes to `<run>.log` next to it. A finished Run is skipped on a rerun, so a
stopped experiment picks up where it left off; an unfinished one stops the
driver (delete that Run folder to retry it).

    uv run python scripts/team_size_curriculum.py
    uv run python scripts/team_size_curriculum.py --smoke   # 2 iterations per Run
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import sys
from pathlib import Path

from ai_soccer.config import load_experiment_file
from ai_soccer.evaluation import evaluate_checkpoint, head_to_head
from ai_soccer.runs import Run
from ai_soccer.train import REPO_ROOT, train

CONFIGS = REPO_ROOT / "configs"
DEFAULT_SOURCE = REPO_ROOT / "runs" / "2v2-warm" / "checkpoints" / "ckpt_001140.pt"

# (Run name, config, Run whose final Checkpoint it warm-starts from; None:
# --source for the first step, "" for no warm-start).
STEPS = [
    ("3v3", "3v3.toml", None),
    ("4v4", "4v4.toml", "3v3"),
    ("5v5", "5v5.toml", "4v4"),
    ("scratch", "5v5-scratch.toml", ""),
]


def summary(r) -> dict:
    """An EvalResult without its per-Match scores."""
    d = dataclasses.asdict(r)
    d.pop("scores")
    return d


def final_checkpoint(run_dir: Path) -> Path:
    run = Run.open(run_dir)
    name = run.latest()
    if name is None:
        raise FileNotFoundError(f"{run_dir} has no Checkpoints")
    return run_dir / "checkpoints" / f"{name}.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default=str(DEFAULT_SOURCE), help="Checkpoint the 3v3 step warm-starts from")
    ap.add_argument("--out", default=str(REPO_ROOT / "runs" / "team-size-curriculum"))
    ap.add_argument("--h2h-matches", type=int, default=512)
    ap.add_argument("--bot-matches", type=int, default=256)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--smoke", action="store_true", help="2 iterations per Run, a Checkpoint every iteration")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done_file = out / "done.json"
    done = json.loads(done_file.read_text(encoding="utf-8")) if done_file.exists() else {}

    for name, cfg, parent in STEPS:
        run_dir = out / name
        if name in done:
            print(f"{name}: finished earlier, skipping", flush=True)
            continue
        init_from = Path(args.source) if parent is None else (final_checkpoint(out / parent) if parent else None)
        exp = load_experiment_file(CONFIGS / cfg)
        if args.device:
            exp.training.device = args.device
        max_iterations = None
        if args.smoke:
            exp.selfplay.checkpoint_interval = 1
            max_iterations = 2
        print(f"{name}: training {cfg}" + (f" from {init_from}" if init_from else " from scratch"), flush=True)
        with open(out / f"{name}.log", "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
            res = train(exp, run_dir, max_iterations=max_iterations, init_from=init_from)
        done[name] = {
            "final": final_checkpoint(run_dir).stem,
            "init_from": str(init_from) if init_from else None,
            "iterations": res.iterations,
            "decision_steps": res.decision_steps,
            "wall_seconds": res.wall_seconds,
        }
        done_file.write_text(json.dumps(done, indent=2), encoding="utf-8")
        print(f"{name}: done, {res.decision_steps:,} Decision Steps in {res.wall_seconds:.0f}s", flush=True)

    device = "cuda" if args.device == "cuda" else "cpu"
    print("evaluating", flush=True)
    (curr, scratch), h2h = head_to_head(out / "5v5", out / "scratch", n_matches=args.h2h_matches, device=device)
    results = {"head_to_head": {"curriculum": curr, "scratch": scratch, **summary(h2h)}}
    for arm in ("5v5", "scratch"):
        ckpt, res = evaluate_checkpoint(out / arm, n_matches=args.bot_matches, device=device)
        results[arm] = {"checkpoint": ckpt, **{opp: summary(r) for opp, r in res.items()}}
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    h = results["head_to_head"]
    print(
        f"curriculum {curr} vs scratch {scratch}: W{h['wins']} D{h['draws']} L{h['losses']}, "
        f"goals {h['goals_for']}-{h['goals_against']}",
        flush=True,
    )
    for arm in ("5v5", "scratch"):
        b = results[arm]["scripted_bot"]
        print(f"{arm} vs Scripted Bot Team: W{b['wins']} D{b['draws']} L{b['losses']}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
