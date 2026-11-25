# ai-soccer

Neural-network Agents learn top-down 2D soccer through Self-play. See
[docs/SPEC.md](docs/SPEC.md) and [GLOSSARY.md](GLOSSARY.md).

## Layout

- `crates/soccer-core`: the simulation (physics, rules, Rays, Observations, rewards,
  Scripted Bot and Random Agents, batched parallel env). Pure Rust.
- `crates/soccer-py`: PyO3 bindings, built with maturin into the Python module `soccer_core`.
- `crates/viewer`: macroquad + egui desktop Viewer running soccer-core directly.
- `python/ai_soccer`: PPO Self-play training (uv-managed; PyTorch with CUDA 12.6 wheels).
- `configs/`: experiment TOML files.

## Develop

```sh
cargo test                                   # Rust tests
cd python && uv sync && uv run pytest        # builds the bindings, runs Python tests
```

Config is TOML with `physics`, `rules`, `sensors` and `rewards` sections; any field you
leave out comes from the preset for `rules.team_size` (`Config::preset` in
`crates/soccer-core/src/config.rs`). Unknown keys are errors.

```python
import soccer_core
env = soccer_core.BatchEnv(1024, config="[rules]\nteam_size = 1\n", seed=0)
obs = env.reset()                                  # float32 [matches, players, obs_len]
obs, rew, done = env.step(env.random_actions())    # actions: int64 [matches, players, 2]
```

Actions and Observations are in each Player's mirrored frame (its Team attacks +x).
Output arrays are reused in place on every call (zero-copy); copy them to keep them.

## Viewer

```sh
cargo run --release -p viewer                    # runs in ./runs
cargo run --release -p viewer -- path/to/runs 1v1   # other folder, preselect run `1v1`
```

Pick an Agent per Team (Scripted Bot, Random, Human, or a Checkpoint of the selected
run). Selecting a run applies its frozen `config.toml`, so its Checkpoints see the
sensors they were trained with, and shows its Rating leaderboard. "Latest of <run>"
follows the run: the Viewer re-reads `checkpoints/` every 2 s and hot-reloads the
newest Checkpoint while a training job runs. Checkpoints sample their Actions, as in
training. Policies run with a small Rust MLP (`soccer_core::policy`, ADR-0002),
checked against PyTorch by a parity fixture (`python/scripts/make_parity_fixture.py`).

To play Matches without a window (e.g. to check a run's Checkpoints):

```sh
cargo run --release -p viewer --example headless -- runs/1v1 latest bot 10
```

Human: WASD / arrows to move,
Space / J to Kick, or a gamepad (left stick / D-pad, A or right trigger). P pauses,
N single-steps while paused. Overlays show each Player's Rays (coloured by kind, as
its Observation reports them, so they change with Occlusion) and current Actions.
Physics, rules and sensor sliders change only the Viewer's Match; nothing is saved.

## Throughput benchmark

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

With sector Rays (`ray_shape = "sector"`, docs/adr/0003-sector-rays.md), measured
2026-11-25 on the same laptop alongside line Rays in the same session:

| Setup                          | Line Ticks/s | Sector Ticks/s |
|--------------------------------|-------------:|---------------:|
| Rust, 1v1, 1024 Matches        | 6.0M         | 2.2M           |
| Rust, 3v3, 1024 Matches        | 0.70M        | 0.49M          |

### Full training loop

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

The first CUDA iterations include warm-up, so short runs read low (60k at 5
iterations on a cold start). Only CUDA meets the target.
