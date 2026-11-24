"""The committed Rust parity fixture is consistent with PyTorch (ADR-0002).

The Rust test `crates/soccer-core/tests/policy.rs` checks Rust inference
reproduces `parity.json` from `parity.policy.bin`; this checks those logits are
what PyTorch computes for those weights, so together Rust matches PyTorch.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ai_soccer.weights import read_policy

FIXTURES = Path(__file__).resolve().parents[2] / "crates" / "soccer-core" / "tests" / "fixtures"

_TORCH = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "elu": nn.ELU, "identity": nn.Identity}


def test_fixture_logits_are_what_torch_computes_from_the_fixture_weights():
    policy = read_policy(FIXTURES / "parity.policy.bin")
    data = json.loads((FIXTURES / "parity.json").read_text(encoding="utf-8"))
    acts = {a for _, _, a in policy.layers}
    assert acts == {"relu", "tanh", "elu", "sigmoid", "identity"}, "fixture should cover every activation"

    mods: list[nn.Module] = []
    for w, b, act in policy.layers:
        lin = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w.copy()))
            lin.bias.copy_(torch.from_numpy(b.copy()))
        mods += [lin, _TORCH[act]()]
    x = torch.tensor(data["inputs"], dtype=torch.float32)
    with torch.no_grad():
        y = nn.Sequential(*mods)(x).numpy()
    np.testing.assert_allclose(y, np.array(data["logits"], dtype=np.float32), rtol=1e-5, atol=1e-6)
