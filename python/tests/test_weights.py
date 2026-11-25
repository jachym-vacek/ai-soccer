"""Rust-readable Policy weight file (docs/policy-weights.md)."""

import struct

import numpy as np
import soccer_core
import torch

from ai_soccer.config import NetworkConfig
from ai_soccer.policy import ActorCritic
from ai_soccer.weights import export_policy, read_policy


def test_header_layout_matches_the_documented_format(tmp_path):
    net = ActorCritic(obs_len=3, network=NetworkConfig(hidden=[2], activation="relu"))
    path = tmp_path / "p.policy.bin"
    spec = soccer_core.observation_spec("").encode("utf-8")
    export_policy(net, path, spec.decode("utf-8"))
    b = path.read_bytes()
    # magic, version 2, obs_len, then the Observation spec (length + UTF-8)
    assert b[:4] == b"AISP"
    assert struct.unpack_from("<3I", b, 4) == (2, 3, len(spec))
    assert b[16 : 16 + len(spec)] == spec
    # n_heads, head sizes (9 movement, 2 kick), n_layers
    off = 16 + len(spec)
    assert struct.unpack_from("<4I", b, off) == (2, 9, 2, 2)
    # layer 0: in=3, out=2, activation "relu"
    off += 16
    assert struct.unpack_from("<2IB", b, off) == (3, 2, 4)
    assert b[off + 9 : off + 13] == b"relu"
    # then 3*2 weights + 2 biases, then layer 1: in=2, out=11, "identity"
    off += 13 + 4 * (6 + 2)
    assert struct.unpack_from("<2IB", b, off) == (2, 11, 8)
    assert b[off + 9 : off + 17] == b"identity"
    assert len(b) == off + 17 + 4 * (2 * 11 + 11)


def test_reference_reader_reproduces_torch_logits(tmp_path):
    torch.manual_seed(0)
    net = ActorCritic(obs_len=20, network=NetworkConfig(hidden=[16, 8], activation="tanh"))
    path = tmp_path / "p.policy.bin"
    export_policy(net, path, soccer_core.observation_spec(""))

    policy = read_policy(path)
    assert policy.obs_len == 20 and policy.head_sizes == [9, 2]
    x = np.random.default_rng(1).standard_normal((5, 20)).astype(np.float32)
    with torch.no_grad():
        expected = net.actor(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(policy.logits(x), expected, rtol=1e-5, atol=1e-6)
