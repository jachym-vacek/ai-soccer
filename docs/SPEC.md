# ai-soccer — Specification

Neural-network Agents learn top-down 2D soccer through Self-play, starting at 1v1 and growing to larger Teams. The priorities, in order: **training performance**, **fun to watch and play against**, **easy to tweak** without touching code.

Vocabulary follows [GLOSSARY.md](../GLOSSARY.md). Key decisions: [ADR-0001](adr/0001-rust-simulation-python-training.md) (Rust simulation, Python training), [ADR-0002](adr/0002-custom-rust-policy-inference.md) (custom Rust inference).

## 1. Architecture

```
ai-soccer/
├── Cargo.toml              # Rust workspace
├── crates/
│   ├── soccer-core/        # simulation: physics, rules, Rays, Observations. No graphics/Python deps.
│   ├── soccer-py/          # PyO3 bindings (built with maturin) → Python module `soccer_core`
│   └── viewer/             # macroquad + egui desktop app
├── python/                 # training package (uv-managed)
│   └── ai_soccer/          # PPO, Self-play, Opponent Pool, Ratings, export
├── configs/                # experiment TOML files + per-team-size presets
└── runs/<name>/            # one folder per training run
```

- **soccer-core** owns the full simulation State and exposes a batched API: step N Matches at once, parallelised across cores (rayon), returning Observations, rewards and done flags as contiguous arrays (zero-copy into numpy).
- **Training** (Python/PyTorch) calls the batched env, runs PPO, and writes Checkpoints, Ratings and TensorBoard logs to `runs/<name>/`.
- **Viewer** links soccer-core directly and runs Policies with its own Rust MLP inference (ADR-0002). It talks to training only through the `runs/` folder (polling for new files).
- Platform: native Windows (no WSL). Python version pinned by `uv` to whatever PyTorch supports best.

## 2. Game

### Pitch and physics
- Top-down, continuous 2D. Players and Ball are circles; the Pitch is a rectangle with walls everywhere except the two Goal mouths. The Ball never leaves play.
- Hand-written physics: circle–circle and circle–wall collisions, linear damping (friction), max Player speed, configurable masses and restitution.
- Fixed timestep: **60 Ticks per simulated second**. Fully deterministic given a seed.
- A **Goal** is scored when the Ball fully crosses the goal line inside the Goal mouth. After a Goal: Kickoff.
- **Kickoff**: Ball at centre, Players at symmetric starting positions equidistant from the Ball; nobody has possession. Then the Ball and every Player are each nudged by a seeded random offset within `rules.kickoff_jitter` (default 0.5 m; 0 keeps exact symmetry), so the same Policy on both sides doesn't run head-on into a pinned Ball.
- **Match length**: 60 simulated seconds (configurable).
- **Stalemate Reset**: if the Ball moves less than a threshold for N seconds (configurable), reset to Kickoff.
- **Pitch size** and the Kickoff formation scale with Team size via presets (small for 1v1, larger for 3v3+; each Team's Players spread over an arc of `rules.kickoff_spread_degrees` at `rules.kickoff_distance` from the Ball), each overridable.

### Rules
Minimal by default: no offside, no fouls, no throw-ins, no goalkeepers. Additional rules are **Rule Switches** in the config, off by default (none required for v1; the mechanism must exist so they can be added later).

### Kick
- Effective only when the Ball is within Kick reach (configurable distance from Player edge).
- Fixed impulse strength (configurable), direction = **from Player centre to Ball centre** — aiming is done by positioning.
- Kick cooldown ≈ 0.25 s (configurable).
- Dribbling is emergent: running into the Ball pushes it.

## 3. Agents

### Action
Multi-discrete, chosen on each **Decision Step** (every 4 Ticks → 15 decisions/s; configurable) and repeated in between:
- Movement: 9 options (8 directions + stand still).
- Kick: yes / no.

### Observation
Always expressed in a mirrored frame where the Player's Team attacks to the right, so one Policy plays either side.

- **Rays**: 32 Rays (configurable) evenly spaced over 360°. No facing direction. Each Ray reports a normalised distance (1.0 = nothing seen within max range) for each of six kinds: wall, Ball, teammate, opponent, own Goal, opponent Goal. `ray_shape` picks thin lines (the preset default) or sectors: each Ray covers its whole 360°/R wedge and reports the nearest thing of each kind whose width overlaps it (distance to its nearest edge), so a small Ball never falls between Rays; walls are measured along the wedge's centre line, and a Goal mouth counts when any part of it lies in the wedge (docs/adr/0003-sector-rays.md). Experiment configs use sectors.
- **Occlusion** (configurable, **on by default**): a line Ray stops at the first thing it hits, so things can be hidden behind other Players; a sector Ray hides a thing only when nearer things cover all of its width within the wedge. With Occlusion off, each kind is reported independently (see-through).
- **Body Sense**: own velocity (x, y), Ball-within-Kick-reach flag, remaining Kick cooldown.
- **Frame stack**: the last 3 Observations (configurable) are concatenated, giving the Policy motion information.
- No Score, no clock in v1.

Observation size is independent of Team size — the basis for transferring Policies between Team sizes.

### Agent kinds
- **Policy**: neural network; default MLP, 2 hidden layers × 256 units (configurable). Restricted to stacked dense layers + standard activations (ADR-0002).
- **Scripted Bot**: moves to a point behind the Ball (opposite side from the opponent Goal) and Kicks when in reach and lined up with the opponent Goal (Kicking whenever in reach would often send the Ball backwards).
- **Random**: uniform random Actions.
- **Human**: keyboard or gamepad in the Viewer.

### Teams
One shared Policy controls every Player on a Team; each acts on its own Observation; no communication channel.

## 4. Training

- **Algorithm**: PPO, adapted from a proven single-file CleanRL-style implementation, extended for Self-play. Tweaking happens via config, not code edits.
- **Rewards**:
  - **Goal Reward**: +1 scoring / −1 conceding, shared by the whole Team.
  - **Shaping Rewards** (individual, each with a configurable weight and an annealing schedule to 0): proximity to Ball, Ball progress toward opponent Goal, Kicking the Ball. The Kick reward defaults to 0: it is not zero-sum, and in Self-play both Players learned to farm it by pinning the Ball between them and Kicking it back and forth instead of trying to score.
- **Self-play**: Checkpoints saved at a configurable interval into the **Opponent Pool**. Matchmaking: ~80% vs latest Policy, ~20% vs a uniformly sampled past Checkpoint, plus an occasional Match vs the Scripted Bot (all ratios configurable).
- **Ratings**: every Checkpoint gets an Elo Rating, updated from evaluation Matches; persisted as a leaderboard file in the run folder.
- **Team-size progression**: one Team size per run. A run may warm-start from a Checkpoint of a smaller Team size.
- **Device**: CPU vs CUDA (GTX 1650 Ti) both supported; choose by benchmark.
- **Reproducibility**: every run has a seed; same seed + config ⇒ same Matches.
- **Monitoring**: TensorBoard (rewards, Goal rate, Ratings, PPO losses, throughput).

### Configuration
- One TOML file per experiment with sections: `physics`, `rules`, `sensors`, `rewards`, `network`, `training`, `selfplay`. Team-size presets supply defaults.
- Starting a run copies the resolved config into `runs/<name>/config.toml`, frozen.
- Config cannot change during a run.

### Run folder
```
runs/<name>/
├── config.toml          # frozen, fully resolved
├── checkpoints/         # PyTorch state + exported Rust-readable weights per Checkpoint
├── ratings.json         # leaderboard
└── tb/                  # TensorBoard logs
```

## 5. Viewer

Native Rust app (macroquad + egui). v1 features:
- Play / pause / single-step / speed control.
- Pick the Agent for each Team: any Checkpoint, Scripted Bot, or Random, and let a Human take over one of its Players; **follow latest** mode auto-reloads the newest Checkpoint of a run.
- Toggle Ray visualisation (coloured by kind hit) and Action overlay.
- Sliders for physics and Rule Switches — affect only the Viewer's Match, never training.
- Human control of one Player via keyboard or gamepad; the Human's teammates keep playing their Team's Agent (e.g. a Checkpoint).
- Rating leaderboard for the selected run.
- Score and clock display.

## 6. Performance targets

Initial targets, revisited once the benchmark exists:
- Simulation alone: **≥ 1M Ticks/s** for 1v1, aggregate across 8 cores.
- Full training loop: **≥ 50k Decision Steps/s** (per Player) on this laptop.
- A 1v1 Policy beats the Scripted Bot within **~30 minutes** of training.

## 7. Testing

- Rust unit tests for physics and rules: collisions, wall bounces, Goal detection, Kickoff, Stalemate Reset, Kick reach/cooldown, determinism (same seed ⇒ identical trajectory), Observation mirroring symmetry.
- Parity test: Rust MLP inference matches PyTorch on exported weights within tolerance.
- Training smoke test: a few PPO iterations run end-to-end without error and write a Checkpoint.
- Throughput benchmark script for the simulation and the training loop.

## 8. Milestones

1. **Simulation core** — soccer-core with physics, rules, Rays, Observations; PyO3 bindings; tests; throughput benchmark.
2. **Viewer** — watch Scripted Bot / Random Matches; Human play; Ray visualisation; sliders.
3. **1v1 training** — PPO Self-play, Opponent Pool, Ratings, TensorBoard, Checkpoint export.
4. **Checkpoints in the Viewer** — load any Checkpoint, follow latest, leaderboard. **= v1 done**: a 1v1 Policy clearly beats Random and the Scripted Bot, you can watch and play against it, and physics/rewards are tweakable via config.
5. **Larger Teams** — 2v2 and up, presets, warm-start from 1v1.
6. **Later** — memory (recurrent Policy), asymmetric Matches (e.g. 2v1), WASM/web Viewer, extra Rule Switches, Score/clock in Observations, heatmaps and replay recording.

## Out of scope for v1
Recurrent Policies, offside/fouls/throw-ins, continuous actions, facing direction / forward-cone vision, inter-Player communication, live config changes during training, web build.
