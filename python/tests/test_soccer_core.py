"""Smoke tests for the `soccer_core` Python bindings."""

import numpy as np
import pytest

import soccer_core


def test_batch_of_matches_steps_with_contiguous_numpy_outputs():
    env = soccer_core.BatchEnv(8, seed=1)
    assert env.players_per_match == 2
    assert env.observation_len == 3 * (32 * 6 + 4)

    obs = env.reset()
    assert obs.shape == (8, 2, env.observation_len)
    assert obs.dtype == np.float32 and obs.flags.c_contiguous

    for _ in range(20):
        obs, rew, done, goals = env.step(env.random_actions())
    assert obs.shape == (8, 2, env.observation_len)
    assert rew.shape == (8, 2) and rew.dtype == np.float32
    assert done.shape == (8,) and done.dtype == np.bool_
    assert goals.shape == (8, 2) and goals.dtype == np.uint32
    assert np.isfinite(obs).all() and np.isfinite(rew).all()


def test_step_writes_into_the_same_arrays_zero_copy():
    env = soccer_core.BatchEnv(2)
    obs = env.reset()
    obs2, rew, done, goals = env.step(np.zeros((2, 2, 2), dtype=np.int64))
    assert np.shares_memory(obs, obs2)
    _, rew2, _, goals2 = env.step(np.zeros((2, 2, 2), dtype=np.int64))
    assert np.shares_memory(rew, rew2)
    assert np.shares_memory(goals, goals2)


def test_same_seed_gives_identical_trajectories():
    def run(seed):
        env = soccer_core.BatchEnv(4, seed=seed)
        env.reset()
        return [env.step(env.random_actions())[0].copy() for _ in range(30)]

    assert all(np.array_equal(a, b) for a, b in zip(run(3), run(3)))
    assert not all(np.array_equal(a, b) for a, b in zip(run(3), run(4)))


def test_config_toml_overrides_the_preset():
    env = soccer_core.BatchEnv(
        1, config="[rules]\nteam_size = 2\n[sensors]\nrays = 16\nframe_stack = 2\n"
    )
    assert env.players_per_match == 4
    assert env.observation_len == 2 * (16 * 6 + 4)
    assert "team_size = 2" in env.config_toml


def test_invalid_input_raises_value_error():
    with pytest.raises(ValueError):
        soccer_core.BatchEnv(1, config="[physics]\nnot_a_field = 1\n")
    env = soccer_core.BatchEnv(1)
    with pytest.raises(ValueError):
        env.step(np.full((1, 2, 2), 9, dtype=np.int64))


def bot_vs_random(env):
    """Home plays the Scripted Bot, Away plays Random."""
    bot, rnd = env.scripted_bot_actions(), env.random_actions()
    return np.ascontiguousarray(np.concatenate([bot[:, :1], rnd[:, 1:]], axis=1))


def test_scripted_bot_beats_random_agent():
    env = soccer_core.BatchEnv(16, config="[rules]\nmatch_seconds = 30.0\n", seed=0)
    env.reset()
    goals = np.zeros(2)
    for _ in range(env.decision_steps_per_match):
        goals += env.step(bot_vs_random(env))[3].sum(axis=0)
    assert goals[0] > goals[1]


def test_goals_add_up_to_the_score_until_the_match_ends():
    env = soccer_core.BatchEnv(16, config="[rules]\nmatch_seconds = 30.0\n", seed=0)
    env.reset()
    total = np.zeros((16, 2), dtype=np.int64)
    for step in range(1, env.decision_steps_per_match + 1):
        _, _, done, goals = env.step(bot_vs_random(env))
        total += goals
        if step < env.decision_steps_per_match:
            assert not done.any()
            assert (env.scores() == total).all(), step
    assert done.all() and (env.scores() == 0).all()
    assert total.sum() > 0


def test_decision_steps_per_match_comes_from_the_resolved_config():
    env = soccer_core.BatchEnv(1, config="[rules]\nmatch_seconds = 1.0\ndecision_interval_ticks = 7\n")
    assert env.decision_steps_per_match == 9  # ceil(60 Ticks / 7)


def test_a_team_too_big_for_a_match_raises_value_error():
    with pytest.raises(ValueError, match="team_size"):
        soccer_core.BatchEnv(1, config="[rules]\nteam_size = 33\n")


def test_ray_kind_names_follow_the_observation_order():
    assert list(soccer_core.RAY_KINDS) == ["wall", "ball", "teammate", "opponent", "own_goal", "opponent_goal"]
