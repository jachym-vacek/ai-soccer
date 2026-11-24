"""Simulation throughput benchmark through the Python bindings.

    uv run python scripts/bench_sim.py [--matches 1024] [--seconds 5] [--team-size 1]

Steps a BatchEnv with uniformly random Actions (drawn in numpy, as a training
loop would supply them) and reports aggregate Ticks/s and Decision Steps/s.
Each step includes Observations (Rays, frame stack), rewards and dones.
"""

import argparse
import os
import time

import numpy as np

import soccer_core


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=1024)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--team-size", type=int, default=1)
    args = ap.parse_args()

    env = soccer_core.BatchEnv(args.matches, config=f"[rules]\nteam_size = {args.team_size}\n")
    ticks_per_step = 4  # default rules.decision_interval_ticks
    n, p = env.n_matches, env.players_per_match
    rng = np.random.default_rng(0)
    env.reset()

    def actions() -> np.ndarray:
        a = np.empty((n, p, 2), dtype=np.int64)
        a[..., 0] = rng.integers(0, soccer_core.MOVEMENT_OPTIONS, (n, p))
        a[..., 1] = rng.integers(0, 2, (n, p))
        return a

    for _ in range(20):  # warm-up
        env.step(actions())

    steps = 0
    start = time.perf_counter()
    while (elapsed := time.perf_counter() - start) < args.seconds:
        env.step(actions())
        steps += 1

    ticks = steps * n * ticks_per_step
    print(
        f"{args.team_size}v{args.team_size}, {n} Matches, {os.cpu_count()} logical CPUs: "
        f"{ticks / elapsed:,.0f} Ticks/s, "
        f"{steps * n * p / elapsed:,.0f} Decision Steps/s per Player"
    )


if __name__ == "__main__":
    main()
