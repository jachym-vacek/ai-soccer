"""A Run on disk: one training of a Policy and the folder it writes
(docs/run-folder.md). The Viewer reads the same folder (`crates/viewer/src/runs.rs`).

    <run>/config.toml                     frozen experiment config
    <run>/checkpoints/<name>.pt           PyTorch state (CheckpointState)
    <run>/checkpoints/<name>.policy.bin   the Policy for Rust (docs/policy-weights.md)
    <run>/ratings.json                    Elo leaderboard (+ RatingMeta per Checkpoint)
    <run>/init_from.txt                   the warm-start source, if any
    <run>/tb/                             TensorBoard logs
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import Experiment, NetworkConfig, load_experiment_file
from .files import write_atomic
from .policy import ActorCritic
from .selfplay import Ratings
from .weights import export_policy

_PT = ".pt"


@dataclass
class CheckpointState:
    """What a Checkpoint's `.pt` file holds."""

    iteration: int
    decision_steps: int
    obs_len: int
    network: NetworkConfig
    model: dict  # the whole ActorCritic's state dict
    optimizer: dict
    observation: str | None = None  # Observation spec text; None in older Checkpoints


@dataclass
class RatingMeta:
    """Extra leaderboard fields for one Checkpoint in `ratings.json`."""

    iteration: int
    decision_steps: int
    wall_seconds: float
    win_rate_vs_random: float
    win_rate_vs_scripted_bot: float


class Run:
    def __init__(self, path, experiment: Experiment):
        self.dir = Path(path)
        self.experiment = experiment

    @classmethod
    def create(cls, path, exp: Experiment) -> Run:
        """A new Run folder holding `exp` as its frozen config."""
        path = Path(path)
        if (path / "config.toml").exists():
            raise FileExistsError(f"{path} already holds a run; pick a new name")
        (path / "checkpoints").mkdir(parents=True, exist_ok=True)
        (path / "config.toml").write_text(exp.resolved_toml(), encoding="utf-8")
        return cls(path, exp)

    @classmethod
    def open(cls, path) -> Run:
        path = Path(path)
        return cls(path, load_experiment_file(path / "config.toml"))

    @property
    def tb_dir(self) -> Path:
        return self.dir / "tb"

    def checkpoints(self) -> list[str]:
        """Checkpoint names, oldest first (names are zero-padded iterations)."""
        return sorted(p.name[: -len(_PT)] for p in self._ckpt_dir.glob(f"*{_PT}"))

    def latest(self) -> str | None:
        names = self.checkpoints()
        return names[-1] if names else None

    def save_checkpoint(
        self, name: str, net: ActorCritic, opt: torch.optim.Optimizer, iteration: int, decision_steps: int
    ) -> None:
        """Write Checkpoint `name` for both sides: the `.pt` state for Python
        and the `.policy.bin` Policy for Rust, each atomically. Both record
        the Observation spec the Policy was trained with."""
        spec = self.experiment.observation_spec
        state = {
            "iteration": iteration,
            "decision_steps": decision_steps,
            "obs_len": net.obs_len,
            "network": dataclasses.asdict(self.experiment.network),
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "observation": spec,
        }
        write_atomic(self._ckpt_dir / f"{name}{_PT}", lambda tmp: torch.save(state, tmp))
        export_policy(net, self._ckpt_dir / f"{name}.policy.bin", spec)

    def load_checkpoint(self, name: str, device="cpu") -> CheckpointState:
        return Run.load_checkpoint_file(self._ckpt_dir / f"{name}{_PT}", device)

    @staticmethod
    def load_checkpoint_file(path, device="cpu") -> CheckpointState:
        """A Checkpoint's `.pt` from anywhere, e.g. another Run to warm-start from."""
        s = torch.load(path, map_location=device, weights_only=True)
        return CheckpointState(
            iteration=s["iteration"],
            decision_steps=s["decision_steps"],
            obs_len=s["obs_len"],
            network=NetworkConfig(**s["network"]),
            model=s["model"],
            optimizer=s["optimizer"],
            observation=s.get("observation"),
        )

    def save_ratings(self, ratings: Ratings, meta: dict[str, RatingMeta]) -> None:
        extra = {name: dataclasses.asdict(m) for name, m in meta.items()}
        ratings.save(self.dir / "ratings.json", extra=extra)

    def record_init_from(self, path) -> None:
        (self.dir / "init_from.txt").write_text(str(path) + "\n", encoding="utf-8")

    @property
    def _ckpt_dir(self) -> Path:
        return self.dir / "checkpoints"
