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

Pick an Agent per Team (Scripted Bot, Random, or a Checkpoint of the selected run), and
under "Human plays" which Team's first Player you control (highlighted in yellow); its
teammates keep playing the Team's Agent, so you can play alongside a Checkpoint. The
team size slider moves to that Team size's preset Pitch and Kickoff formation. Selecting a run applies its frozen `config.toml`, so its Checkpoints see the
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

## Training

```sh
cd python
uv run python -m ai_soccer.train ../configs/1v1.toml --name my-1v1
uv run python -m ai_soccer.train ../configs/2v2.toml --name my-2v2 \
    --init-from ../runs/my-1v1/checkpoints/ckpt_001520.pt
```

`configs/2v2.toml` to `configs/5v5.toml` use their Team size's preset (Pitch size,
Kickoff formation: `rules.kickoff_distance` and `rules.kickoff_spread_degrees`), each
overridable. One shared Policy plays every Player of a Team; the Goal Reward is shared
by the Team, Shaping Rewards are individual. Observation size does not depend on Team
size, so `--init-from` can warm-start a run from a Checkpoint of a smaller Team size
(network and sensors must match; the source is recorded in `init_from.txt`).

Compare two Runs' Checkpoints head-to-head (same rules and Observations required):

```sh
uv run python -m ai_soccer.evaluation ../runs/a --vs ../runs/b --matches 512
```

The Team-size curriculum experiment (3v3 → 4v4 → 5v5 warm-started from 2v2, against
5v5 from scratch on the same budget) runs unattended into `runs/team-size-curriculum/`:

```sh
uv run python scripts/team_size_curriculum.py          # --smoke for a 2-iteration dry run
```

Reference 2v2 run (2026-11-25, `runs/2v2-warm`): `configs/2v2.toml` warm-started from the
1v1 `ckpt_001520`, 150M Decision Steps in 67 min on CUDA. Before any 2v2 training the 1v1
Policy draws even with a 2v2 Scripted Bot Team (W30 D73 L25 over 128 Matches); it dips
for ~80 iterations while adapting, then pulls ahead. Its final `ckpt_001140` over 256
fresh evaluation Matches: Scripted Bot Team W199 D47 L10 (goals 414-47), Random W255 D1
L0 (2042-5).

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

Larger Teams, measured 2026-11-25 on the same laptop in one session (Rust, 1024 Matches;
Decision Steps/s per Player in brackets):

| Team size | Line Ticks/s   | Sector Ticks/s  |
|-----------|---------------:|----------------:|
| 1v1       | 5.5M (2.7M)    | 2.7M (1.3M)     |
| 2v2       | 2.1M (2.1M)    | 1.0M (1.0M)     |
| 3v3       | 1.4M (2.1M)    | 0.56M (0.84M)   |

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
