"""Experiment config (docs/SPEC.md §4 "Configuration").

One TOML file per experiment. The simulation sections (`physics`, `rules`,
`sensors`, `rewards`) are resolved by `soccer_core` against the preset for
`rules.team_size`; `network`, `training` and `selfplay` are defined here.
Unknown keys are errors everywhere so typos never pass silently.
"""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field

import soccer_core

SIM_SECTIONS = tuple(soccer_core.SIM_SECTIONS)  # owned by soccer-core (ADR-0004)
ACTIVATIONS = ("relu", "tanh", "sigmoid", "elu", "identity")


@dataclass
class NetworkConfig:
    """Policy and value MLPs: stacked dense layers + standard activations (ADR-0002)."""

    hidden: list[int] = field(default_factory=lambda: [256, 256])
    activation: str = "tanh"


@dataclass
class TrainingConfig:
    seed: int = 0
    # "auto" picks CUDA when available; benchmark with scripts/bench_train.py.
    device: str = "auto"
    torch_threads: int = 4
    total_decision_steps: int = 200_000_000  # all Players in the training env
    matches: int = 512  # parallel Matches in the training env
    rollout_steps: int = 128  # Decision Steps per Match per PPO iteration
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.995
    gae_lambda: float = 0.95
    minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.0  # 0 = off
    # Shaping Rewards: full weight until `shaping_anneal_start`, then linearly
    # to 0 at `shaping_anneal_end` (fractions of total_decision_steps).
    shaping_anneal_start: float = 0.0
    shaping_anneal_end: float = 0.5
    log_interval: int = 1  # PPO iterations between TensorBoard scalars


@dataclass
class SelfPlayConfig:
    checkpoint_interval: int = 20  # PPO iterations between Checkpoints
    # Matchmaking ratios (normalised): latest Policy, past Checkpoint, Scripted Bot.
    latest_ratio: float = 0.8
    past_ratio: float = 0.2
    scripted_bot_ratio: float = 0.05
    # Distinct past Checkpoints loaded as opponents per PPO iteration.
    past_opponents_active: int = 4
    # Evaluation Matches per opponent when rating a new Checkpoint. 32 made
    # the win rate vs Random swing 0.78-1.00 between neighbouring Checkpoints.
    eval_matches: int = 128
    # How many most recent Checkpoints each new Checkpoint is evaluated against
    # (plus one uniformly sampled older one, the Scripted Bot and Random).
    eval_recent: int = 2
    elo_k: float = 16.0
    elo_initial: float = 1000.0


@dataclass
class Experiment:
    sim_toml: str  # fully resolved simulation sections, from soccer_core
    network: NetworkConfig = field(default_factory=NetworkConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)

    def make_env(self, n_matches: int, seed: int) -> soccer_core.BatchEnv:
        return soccer_core.BatchEnv(n_matches, config=self.sim_toml, seed=seed)

    @property
    def observation_spec(self) -> str:
        """What this experiment's Observations mean (soccer-core's canonical
        text), stored with every Checkpoint."""
        return soccer_core.observation_spec(self.sim_toml)

    @property
    def sim(self) -> dict:
        return tomllib.loads(self.sim_toml)

    def resolved_toml(self) -> str:
        parts = [self.sim_toml.rstrip() + "\n"]
        for name in ("network", "training", "selfplay"):
            parts.append(f"\n[{name}]\n" + _dump_flat(dataclasses.asdict(getattr(self, name))))
        return "".join(parts)


def load_experiment(text: str) -> Experiment:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(str(e)) from e
    sections = {"network": NetworkConfig, "training": TrainingConfig, "selfplay": SelfPlayConfig}
    unknown = set(data) - set(SIM_SECTIONS) - set(sections)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    sim = {k: data[k] for k in SIM_SECTIONS if k in data}
    try:
        env = soccer_core.BatchEnv(1, config=_dump_nested(sim))
    except ValueError as e:
        raise ValueError(f"simulation config: {e}") from e
    built = {name: _build(cls, data.get(name, {}), name) for name, cls in sections.items()}
    exp = Experiment(sim_toml=env.config_toml, **built)
    _validate(exp)
    return exp


def load_experiment_file(path) -> Experiment:
    with open(path, encoding="utf-8") as f:
        return load_experiment(f.read())


def _build(cls, values: dict, section: str):
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(names)
    if unknown:
        raise ValueError(f"unknown keys in [{section}]: {sorted(unknown)}")
    out = cls()
    for k, v in values.items():
        default = getattr(out, k)
        if isinstance(default, bool):
            ok = isinstance(v, bool)
        elif isinstance(default, int):
            ok = isinstance(v, int) and not isinstance(v, bool)
        elif isinstance(default, float):
            ok = isinstance(v, (int, float)) and not isinstance(v, bool)
            v = float(v)
        elif isinstance(default, list):
            ok = isinstance(v, list) and all(isinstance(x, int) and x > 0 for x in v)
        else:
            ok = isinstance(v, type(default))
        if not ok:
            raise ValueError(f"[{section}] {k}: bad value {v!r}")
        setattr(out, k, v)
    return out


def _validate(exp: Experiment) -> None:
    if exp.network.activation not in ACTIVATIONS:
        raise ValueError(f"network.activation must be one of {ACTIVATIONS}")
    if exp.training.device not in ("auto", "cpu", "cuda"):
        raise ValueError("training.device must be auto, cpu or cuda")
    sp = exp.selfplay
    if min(sp.latest_ratio, sp.past_ratio, sp.scripted_bot_ratio) < 0 or (
        sp.latest_ratio + sp.past_ratio + sp.scripted_bot_ratio <= 0
    ):
        raise ValueError("selfplay ratios must be >= 0 and not all 0")
    t = exp.training
    if min(t.matches, t.rollout_steps, t.minibatches, t.update_epochs, sp.checkpoint_interval) < 1:
        raise ValueError(
            "training.matches/rollout_steps/minibatches/update_epochs and "
            "selfplay.checkpoint_interval must be >= 1"
        )


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"cannot write {v!r} as TOML")


def _dump_flat(d: dict) -> str:
    return "".join(f"{k} = {_toml_value(v)}\n" for k, v in d.items())


def _dump_nested(d: dict, prefix: str = "") -> str:
    """Minimal TOML writer for the user's sim sections (tables of scalars/tables)."""
    out = []
    for name, table in d.items():
        path = f"{prefix}{name}"
        if not isinstance(table, dict):
            raise ValueError(f"{path} must be a table")
        scalars = {k: v for k, v in table.items() if not isinstance(v, dict)}
        out.append(f"[{path}]\n" + _dump_flat(scalars))
        subs = {k: v for k, v in table.items() if isinstance(v, dict)}
        if subs:
            out.append(_dump_nested(subs, prefix=f"{path}."))
    return "".join(out)
