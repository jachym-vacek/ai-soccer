"""Self-play pieces: Elo Ratings, matchmaking, Shaping Reward annealing."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .config import SelfPlayConfig

# Opponent ids in a Matchmaker draw; past Checkpoints use their index (>= 0).
LATEST = -1
SCRIPTED_BOT = -2


def shaping_scale(progress: float, start: float, end: float) -> float:
    """Multiplier on Shaping Reward weights: 1 until `start`, linear to 0 at
    `end` (both fractions of training)."""
    if progress <= start:
        return 1.0
    if progress >= end or end <= start:
        return 0.0
    return 1.0 - (progress - start) / (end - start)


class Matchmaker:
    """Draws an opponent per Match: latest Policy, a past Checkpoint from the
    active set (uniform), or the Scripted Bot. With no past Checkpoints yet,
    the past share goes to the latest Policy."""

    def __init__(self, cfg: SelfPlayConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.active_past: list[int] = []

    def set_active_past(self, ids: list[int]) -> None:
        self.active_past = list(ids)

    def sample(self, n: int) -> np.ndarray:
        c = self.cfg
        p = np.array([c.latest_ratio, c.past_ratio, c.scripted_bot_ratio], dtype=np.float64)
        if not self.active_past:
            p[0] += p[1]
            p[1] = 0.0
        kind = self.rng.choice(3, size=n, p=p / p.sum())
        out = np.full(n, LATEST, dtype=np.int64)
        out[kind == 2] = SCRIPTED_BOT
        past = kind == 1
        if past.any():
            out[past] = self.rng.choice(np.array(self.active_past), size=int(past.sum()))
        return out


class Ratings:
    """Elo Ratings by name. An optional anchor (e.g. Random) is never updated,
    which keeps the scale from drifting."""

    def __init__(self, initial: float = 1000.0, k: float = 16.0, anchor: str | None = None):
        self.initial, self.k, self.anchor = initial, k, anchor
        self.elo: dict[str, float] = {}
        self.matches: dict[str, int] = {}

    def __getitem__(self, name: str) -> float:
        return self.elo[name]

    def __contains__(self, name: str) -> bool:
        return name in self.elo

    def add(self, name: str, rating: float | None = None) -> None:
        if name not in self.elo:
            self.elo[name] = self.initial if rating is None else rating
            self.matches[name] = 0

    def record(self, a: str, b: str, score_a: float) -> None:
        """One Match result: `score_a` is 1 (a won), 0.5 (draw) or 0 (b won)."""
        expected = 1.0 / (1.0 + 10.0 ** ((self.elo[b] - self.elo[a]) / 400.0))
        delta = self.k * (score_a - expected)
        if a != self.anchor:
            self.elo[a] += delta
        if b != self.anchor:
            self.elo[b] -= delta
        self.matches[a] += 1
        self.matches[b] += 1

    def save(self, path, extra: dict[str, dict] | None = None) -> None:
        extra = extra or {}
        board = sorted(self.elo, key=lambda n: -self.elo[n])
        data = {
            "anchor": self.anchor,
            "k": self.k,
            "initial": self.initial,
            "leaderboard": [
                {"name": n, "elo": round(self.elo[n], 2), "matches": self.matches[n], **extra.get(n, {})}
                for n in board
            ],
        }
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path) -> Ratings:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        r = cls(data["initial"], data["k"], data["anchor"])
        for e in data["leaderboard"]:
            r.elo[e["name"]] = e["elo"]
            r.matches[e["name"]] = e["matches"]
        return r
