"""Write the Rust/PyTorch inference parity fixture (ADR-0002).

    uv run python scripts/make_parity_fixture.py

Builds a small Policy whose actor uses every supported activation, exports it
with `export_policy`, and records inputs plus the logits PyTorch computes for
them. `crates/soccer-core/tests/policy.rs` checks Rust reproduces those logits;
`tests/test_parity_fixture.py` checks the committed files still agree.
"""

import json
from pathlib import Path

import numpy as np
import soccer_core
import torch
from torch import nn

from ai_soccer.config import NetworkConfig
from ai_soccer.policy import ActorCritic
from ai_soccer.weights import export_policy

OUT = Path(__file__).resolve().parents[2] / "crates" / "soccer-core" / "tests" / "fixtures"
OBS_LEN = 12


def build() -> ActorCritic:
    torch.manual_seed(1234)
    net = ActorCritic(obs_len=OBS_LEN, network=NetworkConfig(hidden=[16], activation="tanh"))
    net.actor = nn.Sequential(
        nn.Linear(OBS_LEN, 16), nn.ReLU(),
        nn.Linear(16, 16), nn.Tanh(),
        nn.Linear(16, 8), nn.ELU(),
        nn.Linear(8, 8), nn.Sigmoid(),
        nn.Linear(8, 11),
    )
    return net


def main() -> None:
    net = build()
    OUT.mkdir(parents=True, exist_ok=True)
    export_policy(net, OUT / "parity.policy.bin", soccer_core.observation_spec(""))
    rng = np.random.default_rng(7)
    x = np.concatenate([
        rng.uniform(0, 1, (6, OBS_LEN)),  # Observation-like values
        rng.standard_normal((4, OBS_LEN)) * 3,  # larger, negative too
        np.zeros((1, OBS_LEN)),
    ]).astype(np.float32)
    with torch.no_grad():
        y = net.actor(torch.from_numpy(x)).numpy()
    data = {"obs_len": OBS_LEN, "inputs": x.tolist(), "logits": y.tolist()}
    (OUT / "parity.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
