# Benchmarks

## Simulation

```sh
cargo run --release -p soccer-core --example bench -- 1024 5 1   # Rust only; append `sector` for sector Rays
cd python && uv run python scripts/bench_sim.py --matches 1024   # through Python
```

Measured 2026-11-24 on the 8-core dev laptop (Windows 11), Random Actions, full
Observations every Decision Step (target: ≥ 1M 1v1 Ticks/s):

| Setup                          | Ticks/s | Decision Steps/s per Player |
|--------------------------------|--------:|----------------------------:|
| Rust, 1v1, 1024 Matches        | 8.0M    | 4.0M                        |
| Python, 1v1, 1024 Matches      | 6.6M    | 3.3M                        |
| Python, 1v1, 4096 Matches      | 4.9M    | 2.4M                        |
| Python, 3v3, 1024 Matches      | 1.6M    | 2.5M                        |

With sector Rays (`ray_shape = "sector"`, [ADR-0003](adr/0003-sector-rays.md)), measured
2026-11-25 on the same laptop alongside line Rays in the same session:

| Setup                          | Line Ticks/s | Sector Ticks/s |
|--------------------------------|-------------:|---------------:|
| Rust, 1v1, 1024 Matches        | 6.0M         | 2.2M           |
| Rust, 3v3, 1024 Matches        | 0.70M        | 0.49M          |

Larger Teams, measured 2026-11-25 on the same laptop in one session (Rust, 1024 Matches;
Decision Steps/s per Player in brackets):

| Team size | Line Ticks/s   | Sector Ticks/s  |
|-----------|---------------:|----------------:|
| 1v1       | 5.5M (2.7M)    | 2.7M (1.3M)     |
| 2v2       | 2.1M (2.1M)    | 1.0M (1.0M)     |
| 3v3       | 1.4M (2.1M)    | 0.56M (0.84M)   |

## Full training loop

```sh
cd python && uv run python scripts/bench_train.py --config ../configs/1v1.toml --device cuda --iterations 8
```

Rollout plus PPO update, measured 2026-11-24 on the same laptop with the default
1v1 config (512 Matches, 128-step rollouts, 256×256 MLP, 4 torch threads); a few
iterations per run (target: ≥ 50k Decision Steps/s per Player):

| Device              | Matches | Iterations | Decision Steps/s per Player | Learner samples/s |
|---------------------|--------:|-----------:|----------------------------:|------------------:|
| CUDA, GTX 1650 Ti   | 512     | 5–8        | 86k–102k                    | 84k–99k           |
| CPU (8 cores)       | 512     | 3          | 15k–17k                     | 15k–16k           |

Per Team size with its config (`configs/<n>v<n>.toml`, sector Rays, Matches scaled so a
PPO iteration stays the same size), CUDA, 8 iterations, measured 2026-11-25:

| Config | Matches | Decision Steps/s per Player | Learner samples/s |
|--------|--------:|----------------------------:|------------------:|
| 1v1    | 512     | 90k                         | 88k               |
| 2v2    | 256     | 87k                         | 84k               |
| 3v3    | 170     | 89k                         | 86k               |

The whole 2v2 reference run, including evaluation Matches, averaged 54k.

The first CUDA iterations include warm-up, so short runs read low (60k at 5
iterations on a cold start). Only CUDA meets the target.
