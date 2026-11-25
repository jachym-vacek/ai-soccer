"""Rust-readable Policy weight files (`*.policy.bin`), see docs/policy-weights.md.

`read_policy` is the reference reader and forward pass the Rust side must match.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch import nn

from .files import write_atomic
from .policy import HEAD_SIZES, ActorCritic

MAGIC = b"AISP"
VERSION = 2  # what export_policy writes; read_policy also reads 1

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


def export_policy(net: ActorCritic, path, observation_spec: str) -> None:
    """Write the actor as a weight file, with the Observation spec it was
    trained with (`soccer_core.observation_spec`). Written to a temp file and
    renamed, so a reader polling the folder never sees a partial file."""
    layers = _actor_layers(net)
    spec = observation_spec.encode("utf-8")
    buf = bytearray(MAGIC)
    buf += struct.pack("<2I", VERSION, net.obs_len)
    buf += struct.pack("<I", len(spec)) + spec
    buf += struct.pack("<I", len(HEAD_SIZES))
    buf += struct.pack(f"<{len(HEAD_SIZES)}I", *HEAD_SIZES)
    buf += struct.pack("<I", len(layers))
    for lin, act in layers:
        w = lin.weight.detach().cpu().numpy().astype("<f4")  # [out, in]
        b = lin.bias.detach().cpu().numpy().astype("<f4")
        name = act.encode("ascii")
        buf += struct.pack("<2IB", lin.in_features, lin.out_features, len(name)) + name
        buf += w.tobytes(order="C") + b.tobytes()
    write_atomic(path, lambda tmp: tmp.write_bytes(bytes(buf)))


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
    spec: str | None  # Observation spec text; None in version-1 files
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
    version, obs_len = struct.unpack_from("<2I", b, 4)
    if version not in (1, 2):
        raise ValueError(f"unsupported policy file version {version}")
    off = 12
    spec = None
    if version >= 2:
        (n,) = struct.unpack_from("<I", b, off)
        spec = b[off + 4 : off + 4 + n].decode("utf-8")
        off += 4 + n
    (n_heads,) = struct.unpack_from("<I", b, off)
    off += 4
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
    return PolicyFile(obs_len, spec, heads, layers)
