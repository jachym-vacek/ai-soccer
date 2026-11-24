"""Ratings, Shaping Reward annealing and Opponent Pool matchmaking."""

import json

import numpy as np
import pytest

from ai_soccer.config import SelfPlayConfig
from ai_soccer.selfplay import LATEST, SCRIPTED_BOT, Matchmaker, Ratings, shaping_scale


def test_elo_worked_example():
    r = Ratings(initial=1000.0, k=32.0)
    r.add("a")
    r.add("b")
    r.record("a", "b", 1.0)  # equal Ratings, a wins: expected 0.5, so ±16
    assert r["a"] == pytest.approx(1016.0)
    assert r["b"] == pytest.approx(984.0)
    r.record("a", "b", 0.5)  # a now 1016 vs 984: expected 0.5460, draw costs a 1.47
    assert r["a"] == pytest.approx(1014.5305, abs=1e-3)


def test_anchor_rating_stays_fixed_and_leaderboard_is_sorted(tmp_path):
    r = Ratings(initial=1000.0, k=32.0, anchor="random")
    r.add("random")
    r.add("ckpt")
    r.record("ckpt", "random", 1.0)
    assert r["random"] == 1000.0 and r["ckpt"] == pytest.approx(1016.0)
    path = tmp_path / "ratings.json"
    r.save(path, extra={"ckpt": {"iteration": 3}})
    board = json.loads(path.read_text())
    assert [e["name"] for e in board["leaderboard"]] == ["ckpt", "random"]
    assert board["leaderboard"][0]["iteration"] == 3
    assert board["leaderboard"][0]["matches"] == 1
    assert Ratings.load(path)["ckpt"] == pytest.approx(1016.0)


@pytest.mark.parametrize(
    ("progress", "expected"),
    [(0.0, 1.0), (0.2, 1.0), (0.35, 0.5), (0.5, 0.0), (0.9, 0.0)],
)
def test_shaping_scale_anneals_linearly_to_zero(progress, expected):
    assert shaping_scale(progress, start=0.2, end=0.5) == pytest.approx(expected)


def test_matchmaking_follows_configured_ratios():
    cfg = SelfPlayConfig(latest_ratio=0.75, past_ratio=0.2, scripted_bot_ratio=0.05)
    mm = Matchmaker(cfg, np.random.default_rng(0))
    assert set(mm.sample(1000)) == {LATEST, SCRIPTED_BOT}  # empty pool: past → latest

    mm.set_active_past([3, 7])
    draws = mm.sample(20_000)
    assert np.mean(draws == LATEST) == pytest.approx(0.75, abs=0.02)
    assert np.mean(draws == SCRIPTED_BOT) == pytest.approx(0.05, abs=0.01)
    assert np.mean(np.isin(draws, [3, 7])) == pytest.approx(0.2, abs=0.02)
    assert np.mean(draws == 3) == pytest.approx(0.1, abs=0.02)
