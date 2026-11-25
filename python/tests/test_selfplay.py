"""Ratings, Shaping Reward annealing and Opponent Pool matchmaking."""

import json

import numpy as np
import pytest

from ai_soccer.config import SelfPlayConfig
from ai_soccer.selfplay import LATEST, SCRIPTED_BOT, Matchmaker, OpponentPool, Ratings, shaping_scale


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


def pool_for(cfg, n=10):
    loads = []

    def load(state):
        loads.append(state["id"])
        return f"policy {state['id']}"

    pool = OpponentPool(cfg, np.random.default_rng(0), n, learner="LEARNER", load=load)
    return pool, loads


def test_an_empty_pool_draws_only_the_learner_and_the_scripted_bot():
    pool, _ = pool_for(SelfPlayConfig(latest_ratio=0.5, past_ratio=0.5, scripted_bot_ratio=0.5))
    _, agents = pool.draw(np.arange(10))
    assert {a if a == "LEARNER" else type(a).__name__ for a in agents} == {"LEARNER", "ScriptedBotAgent"}


def test_draws_seat_the_learner_and_bot_before_pool_policies_in_index_order():
    pool, _ = pool_for(SelfPlayConfig(latest_ratio=0.2, past_ratio=1.0, scripted_bot_ratio=0.2, past_opponents_active=3))
    for i in range(3):
        pool.add(f"ckpt_{i}", {"id": i})
    pool.refresh()
    matches, agents = pool.draw(np.arange(10))
    assert sorted(matches.tolist()) == list(range(10))
    pool_ids = [int(a.split()[1]) for a in agents if isinstance(a, str) and a.startswith("policy")]
    assert pool_ids == sorted(pool_ids) and pool_ids
    first_pool = next(i for i, a in enumerate(agents) if isinstance(a, str) and a.startswith("policy"))
    assert all(not (isinstance(a, str) and a.startswith("policy")) for a in agents[:first_pool])


def test_pool_policies_are_loaded_once_and_only_after_the_pool_grows():
    cfg = SelfPlayConfig(latest_ratio=0.0, past_ratio=1.0, scripted_bot_ratio=0.0, past_opponents_active=2)
    pool, loads = pool_for(cfg)
    pool.add("ckpt_0", {"id": 0})
    pool.add("ckpt_1", {"id": 1})
    pool.add("ckpt_2", {"id": 2})
    pool.refresh()
    active = list(pool.active)
    assert len(active) == 2 and sorted(loads) == active
    pool.draw(np.arange(10))
    pool.refresh()  # the pool didn't grow: same active set, nothing reloaded
    assert pool.active == active and sorted(loads) == active
    _, a = pool.draw(np.arange(10))
    _, b = pool.draw(np.arange(10))
    assert {x for x in a} <= {f"policy {i}" for i in active}
    assert len(pool) == 3 and pool.names == ["ckpt_0", "ckpt_1", "ckpt_2"]


def test_eval_opponents_are_random_the_bot_the_recent_checkpoints_and_one_older():
    pool, _ = pool_for(SelfPlayConfig(eval_recent=2))
    assert set(pool.eval_opponents()) == {"random", "scripted_bot"}
    for i in range(5):
        pool.add(f"ckpt_{i}", {"id": i})
    names = list(pool.eval_opponents())
    assert names[:4] == ["random", "scripted_bot", "ckpt_3", "ckpt_4"]
    assert len(names) == 5 and names[4] in {"ckpt_0", "ckpt_1", "ckpt_2"}
