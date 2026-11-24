"""Full training-loop throughput benchmark (rollout + PPO update).

    uv run python scripts/bench_train.py [--device cpu|cuda] [--iterations 5]
        [--config ../configs/1v1.toml] [--matches 256] [--threads 4]

Runs a few PPO iterations into a temporary run folder (no Checkpoints) and
reports Decision Steps/s per Player (every Player in the training env, as in
bench_sim.py) and learner samples/s (the Players whose experience is trained on).
"""

import argparse
import os
import tempfile
from pathlib import Path

from ai_soccer.config import load_experiment, load_experiment_file
from ai_soccer.train import train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--matches", type=int)
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()

    exp = load_experiment_file(args.config) if args.config else load_experiment("")
    exp.training.device = args.device
    exp.selfplay.checkpoint_interval = 10**9
    if args.matches:
        exp.training.matches = args.matches
    if args.threads:
        exp.training.torch_threads = args.threads
    with tempfile.TemporaryDirectory() as d:
        res = train(exp, Path(d) / "bench", max_iterations=args.iterations, log=lambda *_: None)
    t = exp.training
    print(
        f"device={args.device} matches={t.matches} rollout={t.rollout_steps} "
        f"hidden={exp.network.hidden} torch_threads={t.torch_threads} cpus={os.cpu_count()}: "
        f"{res.decision_steps_per_second:,.0f} Decision Steps/s per Player, "
        f"{res.learner_samples_per_second:,.0f} learner samples/s"
    )


if __name__ == "__main__":
    main()
