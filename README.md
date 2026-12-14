<div align="center">

# ai-soccer

*Neural networks learning 2D soccer by playing against themselves.*

<img src="docs/assets/match.gif" width="720" alt="A 2v2 match seen from above: the blue trained team gets past two red scripted bots and scores.">

![Rust 2024](https://img.shields.io/badge/rust-2024-orange?logo=rust)
![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-PPO-EE4C2C?logo=pytorch&logoColor=white)

</div>

The players start out moving at random and learn from goals, plus small early rewards for getting to the ball and moving it towards the opponent's goal. They don't see the whole pitch, only what their rays hit. One network controls every player on a team.

The game is written in Rust and trained with PPO in PyTorch. On an 8-core laptop the simulation reaches 8 million 1v1 ticks per second. The 2v2 network in the GIF took 67 minutes to train on a GTX 1650 Ti, starting from a 1v1 network. It plays blue, against a scripted bot.

## Try it

You need [Rust](https://rustup.rs). This opens the viewer. Pick a side under "Human plays" to join in with WASD and Space, or a gamepad:

```sh
cargo run --release -p viewer
```

Trained networks aren't in the repo. To train your own you also need [uv](https://docs.astral.sh/uv/), and preferably an NVIDIA GPU:

```sh
cd python
uv run python -m ai_soccer.train ../configs/1v1.toml --name my-1v1
```

The viewer picks up new checkpoints while training runs, so you can watch it improve.

![The viewer, with one player's rays drawn over the pitch](docs/assets/viewer.png)

## Docs

- [Viewer](docs/viewer.md): controls, overlays, playing alongside a trained team
- [Training](docs/training.md): configs, warm starts, the 2v2 run, using the env from Python
- [Benchmarks](docs/benchmarks.md): simulation and training speed
- [Spec](docs/SPEC.md), [glossary](GLOSSARY.md) and [design decisions](docs/adr)

Tests: `cargo test`, and `uv run pytest` in `python/`.
