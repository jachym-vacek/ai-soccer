# Rust simulation core, Python training

The simulation (physics, rules, Observations) lives in a Rust crate exposed to Python through PyO3/maturin as a batched, vectorised environment; training is PyTorch in Python. Throughput is bounded by the simulation, not the tiny Policy networks, and JAX — the usual route to fast vectorised envs — has no GPU support on native Windows, which is our training platform.

## Considered Options

- **Pure Python + numpy simulation**: simplest, but roughly 10–50× slower once multi-Player collisions and Ray casting are involved.
- **JAX simulation on GPU**: excellent throughput, but requires WSL on Windows.
- **Rust core (chosen)**: fast, deterministic, multi-core via rayon, and the same crate powers the Viewer, so what you watch is exactly what was trained on.
