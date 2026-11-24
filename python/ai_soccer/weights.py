"""Rust-readable Policy weight files (`*.policy.bin`), see docs/policy-weights.md.

`read_policy` is the reference reader and forward pass the Rust side must match.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch import nn

from .policy import HEAD_SIZES, ActorCritic

MAGIC = b"AISP"
VERSION = 1

_NAMES = {nn.ReLU: "relu", nn.Tanh: "tanh", nn.Sigmoid: "sigmoid", nn.ELU: "elu", nn.Identity: "identity"}


def _actor_layers(net: ActorCritic) -> list[tuple[nn.Linear, str]]:
    mods = list(net.actor)
    out = []
    for i, m in enumerate(mods):
        if isinstance(m, nn.Linear):
            nxt = mods[i + 1] if i + 1 < len(mods) else None
            act = _NAMES[type(nxt)] if nxt is not None and not isinstance(nxt, nn.Linear) else "identity"
            out.append((m, act))
    return out


def export_policy(net: ActorCritic, path) -> None:
    """Write the actor as a weight file. Written to a temp file and renamed, so
    a reader polling the folder never sees a partial file."""
    layers = _actor_layers(net)
    buf = bytearray(MAGIC)
    buf += struct.pack("<3I", VERSION, net.obs_len, len(HEAD_SIZES))
    buf += struct.pack(f"<{len(HEAD_SIZES)}I", *HEAD_SIZES)
    buf += struct.pack("<I", len(layers))
    for lin, act in layers:
        w = lin.weight.detach().cpu().numpy().astype("<f4")  # [out, in]
        b = lin.bias.detach().cpu().numpy().astype("<f4")
        name = act.encode("ascii")
        buf += struct.pack("<2IB", lin.in_features, lin.out_features, len(name)) + name
        buf += w.tobytes(order="C") + b.tobytes()
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(bytes(buf))
    os.replace(tmp, path)


_ACT_FNS = {
    "relu": lambda x: np.maximum(x, 0),
    "tanh": np.tanh,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "elu": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))),
    "identity": lambda x: x,
}


@dataclass
class PolicyFile:
    obs_len: int
    head_sizes: list[int]
    layers: list[tuple[np.ndarray, np.ndarray, str]]  # (W [out, in], b [out], activation)

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for w, b, act in self.layers:
            x = _ACT_FNS[act](x @ w.T + b)
        return x


def read_policy(path) -> PolicyFile:
    b = Path(path).read_bytes()
    if b[:4] != MAGIC:
        raise ValueError("not a policy weight file")
    version, obs_len, n_heads = struct.unpack_from("<3I", b, 4)
    if version != VERSION:
        raise ValueError(f"unsupported policy file version {version}")
    off = 16
    heads = list(struct.unpack_from(f"<{n_heads}I", b, off))
    off += 4 * n_heads
    (n_layers,) = struct.unpack_from("<I", b, off)
    off += 4
    layers = []
    for _ in range(n_layers):
        i, o, n = struct.unpack_from("<2IB", b, off)
        off += 9
        act = b[off : off + n].decode("ascii")
        off += n
        w = np.frombuffer(b, "<f4", i * o, off).reshape(o, i)
        off += 4 * i * o
        bias = np.frombuffer(b, "<f4", o, off)
        off += 4 * o
        layers.append((w, bias, act))
    if off != len(b):
        raise ValueError("trailing bytes in policy file")
    return PolicyFile(obs_len, heads, layers)
