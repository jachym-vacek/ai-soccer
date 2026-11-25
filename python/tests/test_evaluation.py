"""Evaluation Matches between Agents."""

import numpy as np
import torch

from ai_soccer.agents import PolicyAgent, RandomAgent, ScriptedBotAgent
from ai_soccer.config import NetworkConfig, load_experiment
from ai_soccer.evaluation import evaluate, play_matches
from ai_soccer.policy import ActorCritic


def short_matches():
    return load_experiment("[rules]\nmatch_seconds = 20.0\n")


def test_play_matches_returns_final_scores_per_match():
    exp = short_matches()
    bot, rnd = ScriptedBotAgent(), RandomAgent()
    (home_bot, away_bot) = play_matches(exp, [(bot, rnd, 8), (rnd, bot, 8)], seed=0)
    for scores in (home_bot, away_bot):
        assert scores.shape == (8, 2) and scores.dtype.kind in "iu"
    # The Scripted Bot outscores Random whichever side it plays.
    assert home_bot[:, 0].sum() > home_bot[:, 1].sum()
    assert away_bot[:, 1].sum() > away_bot[:, 0].sum()


def test_evaluate_reports_from_the_candidates_point_of_view():
    exp = short_matches()
    res = evaluate(exp, RandomAgent(), {"scripted_bot": ScriptedBotAgent()}, n_matches=16, seed=1)
    r = res["scripted_bot"]
    assert r.wins + r.draws + r.losses == 16
    assert r.losses > r.wins
    assert r.goals_against > r.goals_for
    assert len(r.scores) == 16 and all(s in (0.0, 0.5, 1.0) for s in r.scores)


def test_policy_agent_plays_valid_actions():
    exp = short_matches()
    env = exp.make_env(4, seed=0)
    net = ActorCritic(env.observation_len, NetworkConfig(hidden=[8]))
    agent = PolicyAgent(net)
    obs = env.reset()
    seats = np.stack([np.arange(4), np.ones(4, dtype=np.int64)], axis=1)
    a = agent.act(env, obs[seats[:, 0], seats[:, 1]], seats)
    assert a.shape == (4, 2) and a.dtype == np.int64
    assert (a[..., 0] < 9).all() and (a[..., 1] < 2).all()


def test_play_matches_counts_goals_whatever_the_reward_weights():
    plain = play_matches(short_matches(), [(ScriptedBotAgent(), RandomAgent(), 8)], seed=0)[0]
    no_goal_reward = load_experiment("[rules]\nmatch_seconds = 20.0\n[rewards]\ngoal = 0.0\nball_proximity = 1.0\n")
    odd = play_matches(no_goal_reward, [(ScriptedBotAgent(), RandomAgent(), 8)], seed=0)[0]
    assert plain.sum() > 0
    assert np.array_equal(plain, odd)


def test_evaluation_leaves_the_training_random_stream_untouched():
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    net = ActorCritic(short_matches().make_env(1, seed=0).observation_len, NetworkConfig(hidden=[8]))
    torch.manual_seed(5)
    evaluate(short_matches(), PolicyAgent(net), {"random": RandomAgent()}, n_matches=2, seed=0)
    assert torch.equal(torch.rand(3), expected)


def _run_with_checkpoint(path, toml, seed):
    from ai_soccer.runs import Run

    exp = load_experiment(toml)
    run = Run.create(path, exp)
    torch.manual_seed(seed)
    net = ActorCritic(exp.make_env(1, seed=0).observation_len, exp.network)
    run.save_checkpoint("ckpt_000001", net, torch.optim.Adam(net.parameters()), iteration=1, decision_steps=1)
    return path


SMALL = "[rules]\nmatch_seconds = 10.0\n[network]\nhidden = [8]\n"


def test_head_to_head_plays_one_runs_checkpoint_against_anothers(tmp_path):
    from ai_soccer.evaluation import head_to_head

    a = _run_with_checkpoint(tmp_path / "a", SMALL, seed=0)
    b = _run_with_checkpoint(tmp_path / "b", SMALL + "[rewards]\nball_proximity = 0.5\n[training]\nmatches = 7\n", seed=1)
    names, r = head_to_head(a, b, n_matches=8, seed=0)
    assert names == ("ckpt_000001", "ckpt_000001")
    assert r.wins + r.draws + r.losses == 8
    _, back = head_to_head(b, a, n_matches=8, seed=0)
    assert back.wins + back.draws + back.losses == 8


def test_head_to_head_refuses_runs_with_different_rules(tmp_path):
    import pytest

    from ai_soccer.evaluation import head_to_head

    a = _run_with_checkpoint(tmp_path / "a", SMALL, seed=0)
    b = _run_with_checkpoint(tmp_path / "b", SMALL.replace("10.0", "20.0"), seed=0)
    with pytest.raises(ValueError, match="rules"):
        head_to_head(a, b, n_matches=2, seed=0)


def test_head_to_head_refuses_runs_trained_on_different_observations(tmp_path):
    import pytest

    from ai_soccer.evaluation import head_to_head

    a = _run_with_checkpoint(tmp_path / "a", SMALL, seed=0)
    b = _run_with_checkpoint(tmp_path / "b", SMALL + "[sensors]\nrays = 16\n", seed=0)
    with pytest.raises(ValueError, match="Observations"):
        head_to_head(a, b, n_matches=2, seed=0)
