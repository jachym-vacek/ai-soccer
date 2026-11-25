"""Collecting Self-play rollouts on a real batched env."""

import numpy as np
import torch

from ai_soccer.agents import PolicyAgent, ScriptedBotAgent
from ai_soccer.config import NetworkConfig, SelfPlayConfig, load_experiment
from ai_soccer.lineup import AWAY
from ai_soccer.policy import ActorCritic
from ai_soccer.rollout import RolloutCollector
from ai_soccer.selfplay import OpponentPool


def setup(selfplay: SelfPlayConfig, n=6, steps=8):
    exp = load_experiment("[rules]\nmatch_seconds = 1.0\n")  # 15 Decision Steps per Match
    env = exp.make_env(n, seed=0)
    torch.manual_seed(0)
    net = ActorCritic(env.observation_len, NetworkConfig(hidden=[8]))
    learner = PolicyAgent(net, name="latest")
    pool = OpponentPool(selfplay, np.random.default_rng(0), n, learner, load=lambda s: PolicyAgent(net))
    return env, RolloutCollector(env, net, pool, steps, "cpu")


def test_a_rollout_fills_t_by_n_by_p_buffers():
    env, c = setup(SelfPlayConfig())
    r = c.collect()
    T, N, P, O = 8, 6, 2, env.observation_len
    assert r.obs.shape == (T, N, P, O) and r.act.shape == (T, N, P, 2)
    for buf in (r.logp, r.rew, r.val, r.mask):
        assert buf.shape == (T, N, P)
    assert r.done.shape == (T, N) and r.next_obs.shape == (N, P, O) and r.next_done.shape == (N,)
    assert r.seconds > 0


def test_against_the_scripted_bot_only_home_players_are_learner_samples():
    _, c = setup(SelfPlayConfig(latest_ratio=0.0, past_ratio=0.0, scripted_bot_ratio=1.0))
    r = c.collect()
    assert r.mask[..., 0].all() and not r.mask[..., 1].any()


def test_in_pure_self_play_every_player_is_a_learner_sample():
    _, c = setup(SelfPlayConfig(latest_ratio=1.0, past_ratio=0.0, scripted_bot_ratio=0.0))
    assert c.collect().mask.all()


def test_ended_matches_are_reseated_and_counted():
    _, c = setup(SelfPlayConfig(), steps=20)
    drawn = []
    original = c.pool.draw
    c.pool.draw = lambda matches: (drawn.append(np.asarray(matches).tolist()), original(matches))[1]
    r = c.collect()
    assert r.matches_finished == 6
    assert drawn == [list(range(6))]  # every Match ended on the same Decision Step
    assert r.done[15].all() and not r.done[:15].any()


def test_reseating_follows_the_draw_for_the_next_match():
    _, c = setup(SelfPlayConfig(latest_ratio=1.0, past_ratio=0.0, scripted_bot_ratio=0.0), steps=15)
    c.collect()  # the first Matches end on the last step
    bot = ScriptedBotAgent()
    c.pool.draw = lambda matches: (np.asarray(matches), [bot] * len(matches))
    c.lineup.seat(np.arange(6), AWAY, bot)
    r = c.collect()
    assert not r.mask[..., 1].any()
