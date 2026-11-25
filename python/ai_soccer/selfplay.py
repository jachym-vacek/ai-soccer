"""Self-play pieces: the Opponent Pool, matchmaking, Elo Ratings, Shaping
Reward annealing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from .agents import RandomAgent, ScriptedBotAgent
from .config import SelfPlayConfig
from .files import write_atomic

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


class OpponentPool:
    """The past Checkpoints the learner plays against, and the opponent drawn
    for each Match of the training batch.

    `load(actor_state)` turns a Checkpoint's actor weights into an Agent.
    Loading builds a fresh network, which draws from torch's random stream,
    so Policies are loaded only in `refresh()` (start of a PPO iteration) and
    `eval_opponents()`."""

    def __init__(
        self,
        cfg: SelfPlayConfig,
        rng: np.random.Generator,
        n_matches: int,
        learner: object,
        load: Callable[[dict], object],
    ):
        self.cfg, self.rng, self.learner, self.load = cfg, rng, learner, load
        self.bot = ScriptedBotAgent()
        self.names: list[str] = []
        self._states: list[dict] = []  # actor state dicts (CPU)
        self._loaded: dict[int, object] = {}  # Pool index -> Agent
        self._grew = False
        self._mm = Matchmaker(cfg, rng)
        self._drawn = np.full(n_matches, LATEST, dtype=np.int64)  # per Match

    def __len__(self) -> int:
        return len(self._states)

    @property
    def active(self) -> list[int]:
        """Pool indices that past-Checkpoint draws currently come from."""
        return self._mm.active_past

    def add(self, name: str, actor_state: dict) -> None:
        self.names.append(name)
        self._states.append(actor_state)
        self._grew = True

    def refresh(self) -> None:
        """Re-draw the active past opponents if the Pool grew, and keep loaded
        just the Policies that are active or still seated. Matches keep their
        opponent until they end, so re-drawing more often would pile up many
        distinct (slow, small-batch) opponent forwards."""
        if self._grew:
            self._grew = False
            k = min(self.cfg.past_opponents_active, len(self))
            self._mm.set_active_past(sorted(self.rng.choice(len(self), size=k, replace=False).tolist()))
        needed = set(self.active) | {int(i) for i in self._drawn if i >= 0}
        self._loaded = {i: self._loaded.get(i) or self.load(self._states[i]) for i in needed}

    def draw(self, matches) -> tuple[np.ndarray, list]:
        """Draw an opponent for each of `matches`. Returns the Matches and
        their Agents ordered learner and Scripted Bot first, then by Pool
        index, the order to seat them in."""
        matches = np.asarray(matches, dtype=np.int64)
        ids = self._mm.sample(len(matches))
        self._drawn[matches] = ids
        order = np.argsort(ids, kind="stable")
        agents = [
            self.learner if i == LATEST else self.bot if i == SCRIPTED_BOT else self._loaded[int(i)]
            for i in ids[order]
        ]
        return matches[order], agents

    def eval_opponents(self) -> dict[str, object]:
        """Who a new Checkpoint is evaluated against: Random, the Scripted Bot,
        the `eval_recent` latest Checkpoints and one uniformly drawn older one."""
        opps: dict[str, object] = {"random": RandomAgent(), "scripted_bot": ScriptedBotAgent()}
        n = len(self)
        recent = list(range(max(0, n - self.cfg.eval_recent), n))
        older = [i for i in range(n) if i not in recent]
        if older:
            recent.append(int(self.rng.choice(older)))
        for i in recent:
            opps[self.names[i]] = self.load(self._states[i])
        return opps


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
        text = json.dumps(data, indent=2) + "\n"
        write_atomic(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))

    @classmethod
    def load(cls, path) -> Ratings:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        r = cls(data["initial"], data["k"], data["anchor"])
        for e in data["leaderboard"]:
            r.elo[e["name"]] = e["elo"]
            r.matches[e["name"]] = e["matches"]
        return r
