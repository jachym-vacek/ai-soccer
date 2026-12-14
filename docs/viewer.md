# Viewer

```sh
cargo run --release -p viewer                    # runs in ./runs
cargo run --release -p viewer -- path/to/runs 1v1   # other folder, preselect run `1v1`
```

Pick an Agent per Team (Scripted Bot, Random, or a Checkpoint of the selected run), and
under "Human plays" which Team's first Player you control (highlighted in yellow); its
teammates keep playing the Team's Agent, so you can play alongside a Checkpoint. The
team size slider moves to that Team size's preset Pitch and Kickoff formation.

Selecting a run applies its frozen `config.toml`, so its Checkpoints see the sensors
they were trained with, and shows its Rating leaderboard. "Latest of <run>"
follows the run: the Viewer re-reads `checkpoints/` every 2 s and hot-reloads the
newest Checkpoint while a training job runs. Checkpoints sample their Actions, as in
training. Policies run with a small Rust MLP (`soccer_core::policy`, ADR-0002),
checked against PyTorch by a parity fixture (`python/scripts/make_parity_fixture.py`).

To play Matches without a window (e.g. to check a run's Checkpoints):

```sh
cargo run --release -p viewer --example headless -- runs/1v1 latest bot 10
```

## Controls

WASD / arrows to move, Space / J to Kick, or a gamepad (left stick / D-pad, A or right trigger). P pauses,
N single-steps while paused. Overlays show each Player's Rays (coloured by kind, as
its Observation reports them, so they change with Occlusion) and current Actions.
Physics, rules and sensor sliders change only the Viewer's Match; nothing is saved.
